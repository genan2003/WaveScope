#![no_std]
#![no_main]

use defmt::{debug, info, warn};
use embassy_executor::Spawner;
use embassy_stm32::adc::{Adc, SampleTime};
use embassy_stm32::dma::NoDma;
use embassy_stm32::gpio::{Input, Pull};
use embassy_stm32::time::Hertz;
use embassy_stm32::usart::{Config as UsartConfig, InterruptHandler, Uart};
use embassy_stm32::{Config, bind_interrupts, peripherals};

use {defmt_rtt as _, panic_probe as _};

use bytemuck;
use embassy_time::{Delay, Duration, Instant, Timer};
use libm::{cosf, fabsf, sinf};

// --- Configuration Constants ---
const OUTPUT_SAMPLES_PER_CHUNK: usize = 64;
const RECORD_DURATION_SECS: u64 = 10;
const PRE_ROLL_SAMPLES: usize = 2048;

// --- Filter Configuration ---
const SAMPLE_RATE_HZ: f32 = 21560.0;
const HPF_Q: f32 = 0.707;
const LPF_Q: f32 = 0.707;

// --- Kalman Filter Parameters ---
const KALMAN_Q_BASE: f32 = 0.8;
const KALMAN_R_FIXED: f32 = 5.0;

// --- ADAPTIVE KALMAN FILTER PARAMETERS ---
const ADAPTIVE_KALMAN_R_ENABLED: bool = true;
const KALMAN_R_MIN: f32 = 0.5;
const KALMAN_R_MAX: f32 = 50.0;
const INNOVATION_ALPHA: f32 = 0.01;
const INNOVATION_VAR_LOW_THRESH: f32 = 100.0;
const INNOVATION_VAR_HIGH_THRESH: f32 = 2500.0;
const INITIAL_INNOVATION_VARIANCE: f32 =
    (INNOVATION_VAR_LOW_THRESH + INNOVATION_VAR_HIGH_THRESH) / 2.0;

// --- VAD Parameters ---
const VAD_ENABLED: bool = true;
const VAD_ENERGY_ALPHA: f32 = 0.05;
const VAD_NOISE_EST_ALPHA_RISE: f32 = 0.005;
const VAD_NOISE_EST_ALPHA_FALL: f32 = 0.001;
const VAD_SPEECH_THRESH_FACTOR: f32 = 4.5;
const VAD_NOISE_THRESH_FACTOR: f32 = 2.2;
const VAD_MIN_NOISE_LEVEL: f32 = 30.0;
const VAD_HANGOVER_SAMPLES: usize = (SAMPLE_RATE_HZ * 0.15) as usize;

// --- Adaptive HPF Parameters (used if VAD_ENABLED) ---
const ADAPTIVE_HPF_ENABLED: bool = true;
const HPF_CUTOFF_SPEECH_HZ: f32 = 80.0;
const HPF_CUTOFF_NOISE_HZ: f32 = 180.0;

// --- Adaptive LPF Parameters (used if VAD_ENABLED) ---
const ADAPTIVE_LPF_ENABLED: bool = true;
const LPF_CUTOFF_SPEECH_HZ: f32 = 6000.0;
const LPF_CUTOFF_NOISE_HZ: f32 = 3000.0;

// Fallback static cutoffs if VAD_ENABLED = false
const HPF_CUTOFF_STATIC_HZ: f32 = 120.0;
const LPF_CUTOFF_STATIC_HZ: f32 = 4000.0;

// --- Coefficient Smoothing ---
const COEFF_SMOOTH_ALPHA: f32 = 0.002;

// --- Other Processing Coefficients ---
const DC_ESTIMATE_LPF_ALPHA: f32 = 0.001;
const SCALING_FACTOR: f32 = 0.6;
const I16_MAX_F32: f32 = 32767.0;
const I16_MIN_F32: f32 = -32768.0;
const RAW_ADC_DC_OFFSET: i16 = 2048;

// --- Biquad Filter Definitions ---
const PI: f32 = 3.141592653589793;
#[derive(Copy, Clone, Debug)]
struct BiquadCoeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}
fn calculate_hpf_coeffs(fs: f32, fc: f32, q: f32) -> BiquadCoeffs {
    let w0 = 2.0 * PI * fc / fs;
    let cos_w0 = cosf(w0);
    let sin_w0 = sinf(w0);
    let alpha = sin_w0 / (2.0 * q);
    let b0 = (1.0 + cos_w0) / 2.0;
    let b1 = -(1.0 + cos_w0);
    let b2 = (1.0 + cos_w0) / 2.0;
    let a0 = 1.0 + alpha;
    let a1_coeff = -2.0 * cos_w0;
    let a2_coeff = 1.0 - alpha;
    BiquadCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: -a1_coeff / a0,
        a2: -a2_coeff / a0,
    }
}
fn calculate_lpf_coeffs(fs: f32, fc: f32, q: f32) -> BiquadCoeffs {
    let w0 = 2.0 * PI * fc / fs;
    let cos_w0 = cosf(w0);
    let sin_w0 = sinf(w0);
    let alpha = sin_w0 / (2.0 * q);
    let b0 = (1.0 - cos_w0) / 2.0;
    let b1 = 1.0 - cos_w0;
    let b2 = (1.0 - cos_w0) / 2.0;
    let a0 = 1.0 + alpha;
    let a1_coeff = -2.0 * cos_w0;
    let a2_coeff = 1.0 - alpha;
    BiquadCoeffs {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: -a1_coeff / a0,
        a2: -a2_coeff / a0,
    }
}

#[derive(Clone, Copy)]
struct BiquadFilter {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
    w1: f32,
    w2: f32,
}
impl BiquadFilter {
    fn new(coeffs: &BiquadCoeffs) -> Self {
        Self {
            b0: coeffs.b0,
            b1: coeffs.b1,
            b2: coeffs.b2,
            a1: coeffs.a1,
            a2: coeffs.a2,
            w1: 0.0,
            w2: 0.0,
        }
    }
    #[inline(always)]
    fn process(&mut self, x0: f32) -> f32 {
        let w0 = x0 + self.a1 * self.w1 + self.a2 * self.w2;
        let y0 = self.b0 * w0 + self.b1 * self.w1 + self.b2 * self.w2;
        self.w2 = self.w1;
        self.w1 = w0;
        y0
    }
}

bind_interrupts!(struct Irqs { USART3 => InterruptHandler<peripherals::USART3>; });

#[derive(Clone, Copy, PartialEq, Debug, defmt::Format)]
enum ButtonChoice {
    Process,
    Raw,
}

async fn wait_for_either_button_press(
    process_button: &Input<'_>,
    raw_button: &Input<'_>,
) -> ButtonChoice {
    let mut counter: i32 = 0;
    loop {
        let process_high = process_button.is_high();
        let raw_high = raw_button.is_high();

        if counter % 200 == 0 {
            debug!(
                "Button states: Process (PC13) is_high = {}, Raw (PB0) is_high = {}",
                process_high, raw_high
            );
        }
        counter = counter.wrapping_add(1);

        if process_high {
            debug!("Process Button (PC13) pressed!");
            return ButtonChoice::Process;
        }
        if raw_high {
            debug!("Raw Button (PB0) pressed!");
            return ButtonChoice::Raw;
        }
        Timer::after_millis(5).await;
    }
}

async fn wait_for_button_release(button: &Input<'_>) {
    loop {
        if button.is_low() {
            return;
        }
        Timer::after_millis(5).await;
    }
}

static mut INNOVATION_VARIANCE_ESTIMATE: f32 = INITIAL_INNOVATION_VARIANCE;
static mut VAD_IS_SPEECH: bool = false;
static mut PREVIOUS_VAD_IS_SPEECH: bool = false;
static mut VAD_CURRENT_ENERGY: f32 = 0.0;
static mut VAD_NOISE_LEVEL_ESTIMATE: f32 = VAD_MIN_NOISE_LEVEL * VAD_SPEECH_THRESH_FACTOR * 2.0;
static mut VAD_HANGOVER_COUNT: usize = 0;
static mut TARGET_HPF_COEFFS: BiquadCoeffs = BiquadCoeffs {
    b0: 0.0,
    b1: 0.0,
    b2: 0.0,
    a1: 0.0,
    a2: 0.0,
};
static mut TARGET_LPF_COEFFS: BiquadCoeffs = BiquadCoeffs {
    b0: 0.0,
    b1: 0.0,
    b2: 0.0,
    a1: 0.0,
    a2: 0.0,
};

#[embassy_executor::main]
async fn main(_spawner: Spawner) {
    info!(
        "Starting Dual-Mode Audio Recorder. Assumed Sample Rate: {=f32} Hz",
        SAMPLE_RATE_HZ
    );

    let mut sys_config = Config::default();
    {
        use embassy_stm32::rcc::*;
        sys_config.rcc.hse = Some(Hse {
            freq: Hertz(8_000_000),
            mode: HseMode::Bypass,
        });
        sys_config.rcc.pll_src = PllSource::HSE;
        sys_config.rcc.pll = Some(Pll {
            prediv: PllPreDiv::DIV4,
            mul: PllMul::MUL216,
            divp: Some(PllPDiv::DIV2),
            divq: Some(PllQDiv::DIV9),
            divr: None,
        });
        sys_config.rcc.sys = Sysclk::PLL1_P;
        sys_config.rcc.ahb_pre = AHBPrescaler::DIV1;
        sys_config.rcc.apb1_pre = APBPrescaler::DIV4;
        sys_config.rcc.apb2_pre = APBPrescaler::DIV2;
    }
    let p = embassy_stm32::init(sys_config);
    info!("Clocks configured");

    let hpf_coeffs_speech = calculate_hpf_coeffs(SAMPLE_RATE_HZ, HPF_CUTOFF_SPEECH_HZ, HPF_Q);
    let hpf_coeffs_noise = calculate_hpf_coeffs(SAMPLE_RATE_HZ, HPF_CUTOFF_NOISE_HZ, HPF_Q);
    let lpf_coeffs_speech = calculate_lpf_coeffs(SAMPLE_RATE_HZ, LPF_CUTOFF_SPEECH_HZ, LPF_Q);
    let lpf_coeffs_noise = calculate_lpf_coeffs(SAMPLE_RATE_HZ, LPF_CUTOFF_NOISE_HZ, LPF_Q);
    let hpf_coeffs_static = calculate_hpf_coeffs(SAMPLE_RATE_HZ, HPF_CUTOFF_STATIC_HZ, HPF_Q);
    let lpf_coeffs_static = calculate_lpf_coeffs(SAMPLE_RATE_HZ, LPF_CUTOFF_STATIC_HZ, LPF_Q);

    info!("VAD Enabled (for processed): {=bool}", VAD_ENABLED);
    if VAD_ENABLED {
        info!(
            " HPF Speech/Noise Cutoffs: {=f32}/{=f32} Hz",
            HPF_CUTOFF_SPEECH_HZ, HPF_CUTOFF_NOISE_HZ
        );
        info!(
            " LPF Speech/Noise Cutoffs: {=f32}/{=f32} Hz",
            LPF_CUTOFF_SPEECH_HZ, LPF_CUTOFF_NOISE_HZ
        );
    } else {
        info!(
            " Static HPF/LPF Cutoffs: {=f32}/{=f32} Hz",
            HPF_CUTOFF_STATIC_HZ, LPF_CUTOFF_STATIC_HZ
        );
    }
    info!(" VAD Hangover Samples: {=usize}", VAD_HANGOVER_SAMPLES);

    let mut delay = Delay;
    let mut adc = Adc::new(p.ADC1, &mut delay);
    adc.set_sample_time(SampleTime::CYCLES15);
    let mut mic_pin = p.PA3;

    let button_process = Input::new(p.PC13, Pull::Down);
    let button_raw = Input::new(p.PB0, Pull::Down);

    let mut usart_config = UsartConfig::default();
    usart_config.baudrate = 2_000_000;
    let mut uart = Uart::new(p.USART3, p.PD9, p.PD8, Irqs, NoDma, NoDma, usart_config).unwrap();
    info!("Peripherals Initialized. Process Button: PC13, Raw Button: PB0 (VERIFY PB0!)");

    let mut output_buffer = [0i16; OUTPUT_SAMPLES_PER_CHUNK];

    let mut dc_estimate_lpf_state: f32 = 0.0;
    let initial_hpf_coeffs_for_init = if VAD_ENABLED && ADAPTIVE_HPF_ENABLED {
        hpf_coeffs_noise
    } else {
        hpf_coeffs_static
    };
    let initial_lpf_coeffs_for_init = if VAD_ENABLED && ADAPTIVE_LPF_ENABLED {
        lpf_coeffs_noise
    } else {
        lpf_coeffs_static
    };
    let mut hpf_filter = BiquadFilter::new(&initial_hpf_coeffs_for_init);
    let mut lpf_filter = BiquadFilter::new(&initial_lpf_coeffs_for_init);
    let mut kalman_x_hat: f32 = 0.0;
    let mut kalman_p: f32 = 1.0;

    loop {
        info!("Waiting for PROCESS button (PC13) or RAW button (PB0)...");
        let button_choice = wait_for_either_button_press(&button_process, &button_raw).await;

        let (pressed_button_ref, is_raw_mode): (&Input<'_>, bool) = match button_choice {
            ButtonChoice::Process => (&button_process, false),
            ButtonChoice::Raw => (&button_raw, true),
        };

        Timer::after_millis(50).await;
        if pressed_button_ref.is_low() {
            info!(
                "Debounce detected release for {:?}, waiting again.",
                button_choice
            );
            continue;
        }

        let initial_sample_u16 = adc.read(&mut mic_pin);

        if !is_raw_mode {
            info!("PROCESS button confirmed. Starting processed recording pre-roll...");
            dc_estimate_lpf_state = initial_sample_u16 as f32;

            unsafe {
                INNOVATION_VARIANCE_ESTIMATE = INITIAL_INNOVATION_VARIANCE;
                VAD_IS_SPEECH = false;
                PREVIOUS_VAD_IS_SPEECH = false;
                VAD_HANGOVER_COUNT = 0;
                VAD_CURRENT_ENERGY = VAD_MIN_NOISE_LEVEL / 2.0;
                VAD_NOISE_LEVEL_ESTIMATE = VAD_MIN_NOISE_LEVEL * VAD_SPEECH_THRESH_FACTOR * 1.5;
                VAD_NOISE_LEVEL_ESTIMATE = VAD_NOISE_LEVEL_ESTIMATE.max(VAD_MIN_NOISE_LEVEL);

                if VAD_ENABLED {
                    TARGET_HPF_COEFFS = if ADAPTIVE_HPF_ENABLED {
                        hpf_coeffs_noise
                    } else {
                        hpf_coeffs_static
                    };
                    TARGET_LPF_COEFFS = if ADAPTIVE_LPF_ENABLED {
                        lpf_coeffs_noise
                    } else {
                        lpf_coeffs_static
                    };
                } else {
                    TARGET_HPF_COEFFS = hpf_coeffs_static;
                    TARGET_LPF_COEFFS = lpf_coeffs_static;
                }
                let current_target_hpf = TARGET_HPF_COEFFS;
                hpf_filter = BiquadFilter::new(&current_target_hpf);
                let current_target_lpf = TARGET_LPF_COEFFS;
                lpf_filter = BiquadFilter::new(&current_target_lpf);
            }

            let centered_init = initial_sample_u16 as f32 - dc_estimate_lpf_state;
            let hpf_init = hpf_filter.process(centered_init);
            let lpf_init = lpf_filter.process(hpf_init);
            kalman_x_hat = lpf_init;
            kalman_p = 1.0;

            info!(
                "Pre-rolling filters for {=usize} samples...",
                PRE_ROLL_SAMPLES
            );
            let pre_roll_start_time = Instant::now();
            for i in 0..PRE_ROLL_SAMPLES {
                let x_n = adc.read(&mut mic_pin) as f32;
                dc_estimate_lpf_state = DC_ESTIMATE_LPF_ALPHA * x_n
                    + (1.0 - DC_ESTIMATE_LPF_ALPHA) * dc_estimate_lpf_state;
                let centered_f32 = x_n - dc_estimate_lpf_state;

                if VAD_ENABLED {
                    unsafe {
                        let current_abs_energy = fabsf(centered_f32);
                        VAD_CURRENT_ENERGY = (1.0 - VAD_ENERGY_ALPHA) * VAD_CURRENT_ENERGY
                            + VAD_ENERGY_ALPHA * current_abs_energy;
                        VAD_CURRENT_ENERGY = VAD_CURRENT_ENERGY.max(VAD_MIN_NOISE_LEVEL / 10.0);
                        if VAD_CURRENT_ENERGY < VAD_NOISE_LEVEL_ESTIMATE {
                            VAD_NOISE_LEVEL_ESTIMATE = (1.0 - VAD_NOISE_EST_ALPHA_RISE)
                                * VAD_NOISE_LEVEL_ESTIMATE
                                + VAD_NOISE_EST_ALPHA_RISE * VAD_CURRENT_ENERGY;
                        } else {
                            VAD_NOISE_LEVEL_ESTIMATE = (1.0 - VAD_NOISE_EST_ALPHA_FALL)
                                * VAD_NOISE_LEVEL_ESTIMATE
                                + VAD_NOISE_EST_ALPHA_FALL * VAD_CURRENT_ENERGY;
                        }
                        VAD_NOISE_LEVEL_ESTIMATE =
                            VAD_NOISE_LEVEL_ESTIMATE.max(VAD_MIN_NOISE_LEVEL);
                        if VAD_IS_SPEECH {
                            if VAD_CURRENT_ENERGY
                                < VAD_NOISE_LEVEL_ESTIMATE * VAD_NOISE_THRESH_FACTOR
                            {
                                if VAD_HANGOVER_COUNT == 0 {
                                    VAD_IS_SPEECH = false;
                                }
                            } else {
                                VAD_HANGOVER_COUNT = VAD_HANGOVER_SAMPLES;
                            }
                        } else {
                            if VAD_CURRENT_ENERGY
                                > VAD_NOISE_LEVEL_ESTIMATE * VAD_SPEECH_THRESH_FACTOR
                            {
                                VAD_IS_SPEECH = true;
                                VAD_HANGOVER_COUNT = VAD_HANGOVER_SAMPLES;
                            }
                        }
                        if VAD_HANGOVER_COUNT > 0 {
                            VAD_HANGOVER_COUNT -= 1;
                        }
                        if VAD_IS_SPEECH != PREVIOUS_VAD_IS_SPEECH {
                            if ADAPTIVE_HPF_ENABLED {
                                TARGET_HPF_COEFFS = if VAD_IS_SPEECH {
                                    hpf_coeffs_speech
                                } else {
                                    hpf_coeffs_noise
                                };
                            }
                            if ADAPTIVE_LPF_ENABLED {
                                TARGET_LPF_COEFFS = if VAD_IS_SPEECH {
                                    lpf_coeffs_speech
                                } else {
                                    lpf_coeffs_noise
                                };
                            }
                            if i > PRE_ROLL_SAMPLES / 4 {
                                debug!(
                                    "PreRoll VAD State Change: Speech={=bool}, Energy={=f32}, NoiseEst={=f32}",
                                    VAD_IS_SPEECH, VAD_CURRENT_ENERGY, VAD_NOISE_LEVEL_ESTIMATE
                                );
                            }
                        }
                        PREVIOUS_VAD_IS_SPEECH = VAD_IS_SPEECH;
                    }
                }

                unsafe {
                    if ADAPTIVE_HPF_ENABLED && VAD_ENABLED {
                        hpf_filter.b0 = hpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.b0 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b1 = hpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.b1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b2 = hpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.b2 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a1 = hpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.a1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a2 = hpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.a2 * COEFF_SMOOTH_ALPHA;
                    }
                    if ADAPTIVE_LPF_ENABLED && VAD_ENABLED {
                        lpf_filter.b0 = lpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.b0 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b1 = lpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.b1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b2 = lpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.b2 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a1 = lpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.a1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a2 = lpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.a2 * COEFF_SMOOTH_ALPHA;
                    }
                }

                let hpf_out = hpf_filter.process(centered_f32);
                let lpf_out = lpf_filter.process(hpf_out);

                let x_hat_minus_k = kalman_x_hat;
                let p_minus_k = kalman_p + KALMAN_Q_BASE;
                let innovation = lpf_out - x_hat_minus_k;
                let mut current_kalman_r = KALMAN_R_FIXED;
                if ADAPTIVE_KALMAN_R_ENABLED {
                    unsafe {
                        INNOVATION_VARIANCE_ESTIMATE = (1.0 - INNOVATION_ALPHA)
                            * INNOVATION_VARIANCE_ESTIMATE
                            + INNOVATION_ALPHA * innovation * innovation;
                        if INNOVATION_VARIANCE_ESTIMATE > INNOVATION_VAR_HIGH_THRESH {
                            current_kalman_r = KALMAN_R_MIN;
                        } else if INNOVATION_VARIANCE_ESTIMATE < INNOVATION_VAR_LOW_THRESH {
                            current_kalman_r = KALMAN_R_MAX;
                        } else {
                            current_kalman_r = KALMAN_R_FIXED;
                        }
                    }
                }
                let k_k = p_minus_k / (p_minus_k + current_kalman_r);
                kalman_x_hat = x_hat_minus_k + k_k * innovation;
                kalman_p = (1.0 - k_k) * p_minus_k;

                if (i + 1) % (PRE_ROLL_SAMPLES / 4) == 0 && PRE_ROLL_SAMPLES >= 4 {
                    debug!(
                        "Pre-roll: {}/{}, VAD Speech: {=bool}, K_R_adj: {=f32}",
                        i + 1,
                        PRE_ROLL_SAMPLES,
                        unsafe { VAD_IS_SPEECH },
                        current_kalman_r
                    );
                }
            }
            let pre_roll_duration = pre_roll_start_time.elapsed();
            info!(
                "Pre-roll complete. Took {=u64} us. Final VAD Speech: {=bool}, NoiseEst: {=f32}, Energy: {=f32}",
                pre_roll_duration.as_micros(),
                unsafe { VAD_IS_SPEECH },
                unsafe { VAD_NOISE_LEVEL_ESTIMATE },
                unsafe { VAD_CURRENT_ENERGY }
            );

            info!(
                "Starting {=u64} second PROCESSED recording...",
                RECORD_DURATION_SECS
            );
            let start_time = Instant::now();
            let record_duration = Duration::from_secs(RECORD_DURATION_SECS);
            let mut buffer_idx: usize = 0;
            let mut sample_count: u64 = 0;

            while Instant::now() - start_time < record_duration {
                let x_n = adc.read(&mut mic_pin) as f32;
                dc_estimate_lpf_state = DC_ESTIMATE_LPF_ALPHA * x_n
                    + (1.0 - DC_ESTIMATE_LPF_ALPHA) * dc_estimate_lpf_state;
                let centered_f32 = x_n - dc_estimate_lpf_state;

                if VAD_ENABLED {
                    unsafe {
                        let current_abs_energy = fabsf(centered_f32);
                        VAD_CURRENT_ENERGY = (1.0 - VAD_ENERGY_ALPHA) * VAD_CURRENT_ENERGY
                            + VAD_ENERGY_ALPHA * current_abs_energy;
                        VAD_CURRENT_ENERGY = VAD_CURRENT_ENERGY.max(VAD_MIN_NOISE_LEVEL / 10.0);

                        if VAD_CURRENT_ENERGY < VAD_NOISE_LEVEL_ESTIMATE {
                            VAD_NOISE_LEVEL_ESTIMATE = (1.0 - VAD_NOISE_EST_ALPHA_RISE)
                                * VAD_NOISE_LEVEL_ESTIMATE
                                + VAD_NOISE_EST_ALPHA_RISE * VAD_CURRENT_ENERGY;
                        } else {
                            VAD_NOISE_LEVEL_ESTIMATE = (1.0 - VAD_NOISE_EST_ALPHA_FALL)
                                * VAD_NOISE_LEVEL_ESTIMATE
                                + VAD_NOISE_EST_ALPHA_FALL * VAD_CURRENT_ENERGY;
                        }
                        VAD_NOISE_LEVEL_ESTIMATE =
                            VAD_NOISE_LEVEL_ESTIMATE.max(VAD_MIN_NOISE_LEVEL);

                        if VAD_IS_SPEECH {
                            if VAD_CURRENT_ENERGY
                                < VAD_NOISE_LEVEL_ESTIMATE * VAD_NOISE_THRESH_FACTOR
                            {
                                if VAD_HANGOVER_COUNT == 0 {
                                    VAD_IS_SPEECH = false;
                                }
                            } else {
                                VAD_HANGOVER_COUNT = VAD_HANGOVER_SAMPLES;
                            }
                        } else {
                            if VAD_CURRENT_ENERGY
                                > VAD_NOISE_LEVEL_ESTIMATE * VAD_SPEECH_THRESH_FACTOR
                            {
                                VAD_IS_SPEECH = true;
                                VAD_HANGOVER_COUNT = VAD_HANGOVER_SAMPLES;
                            }
                        }
                        if VAD_HANGOVER_COUNT > 0 {
                            VAD_HANGOVER_COUNT -= 1;
                        }

                        if VAD_IS_SPEECH != PREVIOUS_VAD_IS_SPEECH {
                            if ADAPTIVE_HPF_ENABLED {
                                TARGET_HPF_COEFFS = if VAD_IS_SPEECH {
                                    hpf_coeffs_speech
                                } else {
                                    hpf_coeffs_noise
                                };
                            }
                            if ADAPTIVE_LPF_ENABLED {
                                TARGET_LPF_COEFFS = if VAD_IS_SPEECH {
                                    lpf_coeffs_speech
                                } else {
                                    lpf_coeffs_noise
                                };
                            }
                        }
                        PREVIOUS_VAD_IS_SPEECH = VAD_IS_SPEECH;
                    }
                }

                unsafe {
                    if ADAPTIVE_HPF_ENABLED && VAD_ENABLED {
                        hpf_filter.b0 = hpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.b0 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b1 = hpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.b1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b2 = hpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.b2 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a1 = hpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.a1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a2 = hpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_HPF_COEFFS.a2 * COEFF_SMOOTH_ALPHA;
                    }
                    if ADAPTIVE_LPF_ENABLED && VAD_ENABLED {
                        lpf_filter.b0 = lpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.b0 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b1 = lpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.b1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b2 = lpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.b2 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a1 = lpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.a1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a2 = lpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA)
                            + TARGET_LPF_COEFFS.a2 * COEFF_SMOOTH_ALPHA;
                    }
                }

                let hpf_out = hpf_filter.process(centered_f32);
                let lpf_out = lpf_filter.process(hpf_out);

                let x_hat_minus_k = kalman_x_hat;
                let p_minus_k = kalman_p + KALMAN_Q_BASE;
                let innovation = lpf_out - x_hat_minus_k;
                let mut current_kalman_r = KALMAN_R_FIXED;
                if ADAPTIVE_KALMAN_R_ENABLED {
                    unsafe {
                        INNOVATION_VARIANCE_ESTIMATE = (1.0 - INNOVATION_ALPHA)
                            * INNOVATION_VARIANCE_ESTIMATE
                            + INNOVATION_ALPHA * innovation * innovation;
                        if INNOVATION_VARIANCE_ESTIMATE > INNOVATION_VAR_HIGH_THRESH {
                            current_kalman_r = KALMAN_R_MIN;
                        } else if INNOVATION_VARIANCE_ESTIMATE < INNOVATION_VAR_LOW_THRESH {
                            current_kalman_r = KALMAN_R_MAX;
                        } else {
                            current_kalman_r = KALMAN_R_FIXED;
                        }
                    }
                }
                let k_k = p_minus_k / (p_minus_k + current_kalman_r);
                kalman_x_hat = x_hat_minus_k + k_k * innovation;
                kalman_p = (1.0 - k_k) * p_minus_k;

                let scaled_f32 = kalman_x_hat * SCALING_FACTOR;
                let clamped_f32 = scaled_f32.max(I16_MIN_F32).min(I16_MAX_F32);
                let processed_i16 = clamped_f32 as i16;

                sample_count += 1;
                if buffer_idx < OUTPUT_SAMPLES_PER_CHUNK {
                    output_buffer[buffer_idx] = processed_i16;
                    buffer_idx += 1;
                }

                if buffer_idx >= OUTPUT_SAMPLES_PER_CHUNK {
                    let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer);
                    match uart.blocking_write(data_bytes) {
                        Ok(()) => {}
                        Err(e) => {
                            warn!("UART write error: {:?}", e);
                        }
                    }
                    buffer_idx = 0;
                    if VAD_ENABLED && sample_count % ((OUTPUT_SAMPLES_PER_CHUNK * 40) as u64) == 0 {
                        debug!(
                            "VAD: Speech={=bool}, Energy={=f32}, NoiseEst={=f32}, R_adj={=f32}, InnovVarEst={=f32}",
                            unsafe { VAD_IS_SPEECH },
                            unsafe { VAD_CURRENT_ENERGY },
                            unsafe { VAD_NOISE_LEVEL_ESTIMATE },
                            current_kalman_r,
                            unsafe { INNOVATION_VARIANCE_ESTIMATE }
                        );
                    }
                    Timer::after_ticks(0).await;
                }
            }
            let end_time = Instant::now();

            let elapsed_duration = end_time - start_time;
            let elapsed_micros = elapsed_duration.as_micros();

            if elapsed_micros > 0 && sample_count > 0 {
                let estimated_rate = (sample_count as f64 * 1_000_000.0) / elapsed_micros as f64;
                info!(
                    "PROCESSED Recording finished. Samples: {=u64}, Duration: {=u64} us",
                    sample_count, elapsed_micros
                );
                info!("Estimated Sample Rate: {=f64} Hz", estimated_rate);
                let rate_diff_percent =
                    fabsf(estimated_rate as f32 - SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ * 100.0;
                if rate_diff_percent > 5.0 {
                    warn!(
                        "Actual rate ({=f64} Hz) differs by {=f32}% from assumed rate ({=f32} Hz)! Filter tuning may be inaccurate.",
                        estimated_rate, rate_diff_percent, SAMPLE_RATE_HZ
                    );
                    warn!(
                        "Consider updating SAMPLE_RATE_HZ to ~{=f64} Hz and recompiling.",
                        estimated_rate
                    );
                }
            } else {
                warn!(
                    "PROCESSED Recording finished. Could not estimate sample rate (duration or count was zero)."
                );
            }

            if buffer_idx > 0 {
                warn!(
                    "Sending remaining {=usize} PROCESSED i16 values from buffer...",
                    buffer_idx
                );
                let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer[0..buffer_idx]);
                match uart.blocking_write(data_bytes) {
                    Ok(()) => {}
                    Err(e) => {
                        warn!("UART write error on final chunk: {:?}", e);
                    }
                }
            }
        } else {
            // --- RAW AUDIO PATH ---
            info!(
                "RAW button confirmed. Starting {=u64} second RAW recording...",
                RECORD_DURATION_SECS
            );
            let start_time = Instant::now();
            let record_duration = Duration::from_secs(RECORD_DURATION_SECS);
            let mut buffer_idx: usize = 0;
            let mut sample_count: u64 = 0;

            while Instant::now() - start_time < record_duration {
                let adc_val_u16 = adc.read(&mut mic_pin);

                let raw_i16 = (adc_val_u16 as i32 - RAW_ADC_DC_OFFSET as i32)
                    .max(i16::MIN as i32)
                    .min(i16::MAX as i32) as i16;

                sample_count += 1;
                if buffer_idx < OUTPUT_SAMPLES_PER_CHUNK {
                    output_buffer[buffer_idx] = raw_i16;
                    buffer_idx += 1;
                }

                if buffer_idx >= OUTPUT_SAMPLES_PER_CHUNK {
                    let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer);
                    match uart.blocking_write(data_bytes) {
                        Ok(()) => {}
                        Err(e) => {
                            warn!("RAW UART write error: {:?}", e);
                        }
                    }
                    buffer_idx = 0;
                    if sample_count % ((OUTPUT_SAMPLES_PER_CHUNK * 100) as u64) == 0 {
                        debug!(
                            "Raw recording in progress... {} samples sent.",
                            sample_count
                        );
                    }
                    Timer::after_ticks(0).await;
                }
            }
            let end_time = Instant::now();

            let elapsed_duration = end_time - start_time;
            let elapsed_micros = elapsed_duration.as_micros();

            if elapsed_micros > 0 && sample_count > 0 {
                let estimated_rate = (sample_count as f64 * 1_000_000.0) / elapsed_micros as f64;
                info!(
                    "RAW Recording finished. Samples: {=u64}, Duration: {=u64} us",
                    sample_count, elapsed_micros
                );
                info!("Estimated Sample Rate for RAW: {=f64} Hz", estimated_rate);
                let rate_diff_percent =
                    fabsf(estimated_rate as f32 - SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ * 100.0;
                if rate_diff_percent > 5.0 {
                    warn!(
                        "RAW Actual rate ({=f64} Hz) differs by {=f32}% from assumed rate ({=f32} Hz)!",
                        estimated_rate, rate_diff_percent, SAMPLE_RATE_HZ
                    );
                }
            } else {
                warn!(
                    "RAW Recording finished. Could not estimate sample rate (duration or count was zero)."
                );
            }

            if buffer_idx > 0 {
                warn!(
                    "Sending remaining {=usize} RAW i16 values from buffer...",
                    buffer_idx
                );
                let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer[0..buffer_idx]);
                match uart.blocking_write(data_bytes) {
                    Ok(()) => {}
                    Err(e) => {
                        warn!("UART write error on final RAW chunk: {:?}", e);
                    }
                }
            }
        }

        info!("Waiting for {:?} button release...", button_choice);
        wait_for_button_release(pressed_button_ref).await;
        info!("Button released. Ready for next press.");
        Timer::after_millis(100).await;
    }
}
