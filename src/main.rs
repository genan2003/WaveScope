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

use embassy_time::{Delay, Duration, Instant, Timer};

use bytemuck;

use libm::{cosf, fabsf, sinf};

// --- Configuration Constants ---
const OUTPUT_SAMPLES_PER_CHUNK: usize = 64;
const RECORD_DURATION_SECS: u64 = 10;
const PRE_ROLL_SAMPLES: usize = 512;

// --- Filter Configuration ---
const SAMPLE_RATE_HZ: f32 = 26889.0;
const HPF_CUTOFF_FREQ_HZ: f32 = 300.0;
const HPF_Q: f32 = 0.707;
const LPF_CUTOFF_FREQ_HZ: f32 = 3800.0;
const LPF_Q: f32 = 0.707;

// --- Kalman Filter Parameters (SOFT TUNING) ---
const KALMAN_Q: f32 = 0.1;
const KALMAN_R: f32 = 10.0;

// --- Other Processing Coefficients ---
const DC_ESTIMATE_LPF_ALPHA: f32 = 0.001;
const SCALING_FACTOR: f32 = 100.0;
const I16_MAX_F32: f32 = 32767.0;
const I16_MIN_F32: f32 = -32768.0;

// --- Biquad Filter Definitions ---
const PI: f32 = 3.141592653589793;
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
    let sin_w0 = libm::sinf(w0);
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
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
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
    fn reset(&mut self) {
        self.w1 = 0.0;
        self.w2 = 0.0;
    }
}
// --- End Biquad ---

// --- Interrupt Binding ---
bind_interrupts!(struct Irqs { USART3 => InterruptHandler<peripherals::USART3>; });

// --- Button Helper Functions ---
async fn wait_for_button_press(button: &Input<'_>) {
    let mut counter: i32 = 0;
    loop {
        let is_high = button.is_high();
        if counter % 200 == 0 {
            debug!("Button (PC13) state is_high = {}", is_high);
        }
        counter = counter.wrapping_add(1);
        if is_high {
            debug!("Button pressed! (is_high = true)");
            return;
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

#[embassy_executor::main]
async fn main(_spawner: Spawner) {
    info!("Starting HPF+LPF+Kalman(Soft) Filter Recorder w/ Rate Estimation");

    // --- Clock Configuration ---
    let mut config = Config::default();
    {
        use embassy_stm32::rcc::*;
        config.rcc.hse = Some(Hse {
            freq: Hertz(8_000_000),
            mode: HseMode::Bypass,
        });
        config.rcc.pll_src = PllSource::HSE;
        config.rcc.pll = Some(Pll {
            prediv: PllPreDiv::DIV4,
            mul: PllMul::MUL216,
            divp: Some(PllPDiv::DIV2),
            divq: Some(PllQDiv::DIV9),
            divr: None,
        });
        config.rcc.sys = Sysclk::PLL1_P;
        config.rcc.ahb_pre = AHBPrescaler::DIV1;
        config.rcc.apb1_pre = APBPrescaler::DIV4;
        config.rcc.apb2_pre = APBPrescaler::DIV2;
    }
    let p = embassy_stm32::init(config);
    info!("Clocks configured");

    // --- Calculate Filter Coefficients ---
    let hpf_coeffs = calculate_hpf_coeffs(SAMPLE_RATE_HZ, HPF_CUTOFF_FREQ_HZ, HPF_Q);
    let lpf_coeffs = calculate_lpf_coeffs(SAMPLE_RATE_HZ, LPF_CUTOFF_FREQ_HZ, LPF_Q);
    info!(
        "HPF/LPF Coeffs calculated for assumed Fs={=f32} Hz.",
        SAMPLE_RATE_HZ
    );
    info!(
        "Kalman Params (Soft): Q={=f32}, R={=f32}",
        KALMAN_Q, KALMAN_R
    );

    // --- Peripheral Initialization ---
    let mut delay = Delay;
    let mut adc = Adc::new(p.ADC1, &mut delay);
    adc.set_sample_time(SampleTime::CYCLES15);
    let mut mic_pin = p.PA3;
    let button = Input::new(p.PC13, Pull::Down);
    let mut usart_config = UsartConfig::default();
    usart_config.baudrate = 2_000_000;
    let mut uart = Uart::new(p.USART3, p.PD9, p.PD8, Irqs, NoDma, NoDma, usart_config).unwrap();
    info!("Peripherals Initialized");

    // --- Main Application Loop ---
    let mut output_buffer = [0i16; OUTPUT_SAMPLES_PER_CHUNK];
    let mut dc_estimate_lpf_state: f32 = 0.0; // Will be initialized before each recording
    let mut hpf_filter = BiquadFilter::new(&hpf_coeffs);
    let mut lpf_filter = BiquadFilter::new(&lpf_coeffs);
    let mut kalman_x_hat: f32 = 0.0; // Will be initialized
    let mut kalman_p: f32 = 1.0; // Will be initialized

    loop {
        info!("Waiting for button press...");
        wait_for_button_press(&button).await;

        // --- Filter/Processing State Initialization (first pass) ---
        let initial_sample_u16 = adc.read(&mut mic_pin);
        let initial_sample_f32 = initial_sample_u16 as f32;
        dc_estimate_lpf_state = initial_sample_f32; // Initialize DC estimate
        hpf_filter.reset(); // Reset biquad states
        lpf_filter.reset(); // Reset biquad states
        // Initial values for Kalman based on first (likely zero after centered) sample
        let centered_init = initial_sample_f32 - dc_estimate_lpf_state; // will be 0.0
        let hpf_init = hpf_filter.process(centered_init); // will be 0.0
        let lpf_init = lpf_filter.process(hpf_init); // will be 0.0
        kalman_x_hat = lpf_init; // kalman_x_hat = 0.0
        kalman_p = 1.0; // Initial error covariance

        Timer::after_millis(50).await; // Debounce
        if button.is_low() {
            info!("Debounce detected release, waiting again.");
            continue;
        }

        info!(
            "Button pressed! Pre-rolling filters for {=usize} samples...",
            PRE_ROLL_SAMPLES
        );

        // --- Pre-roll Loop for Filter Settling ---
        let pre_roll_start_time = Instant::now();
        for i in 0..PRE_ROLL_SAMPLES {
            let x_n = adc.read(&mut mic_pin) as f32;

            // Perform all signal processing steps to update filter states
            dc_estimate_lpf_state =
                DC_ESTIMATE_LPF_ALPHA * x_n + (1.0 - DC_ESTIMATE_LPF_ALPHA) * dc_estimate_lpf_state;
            let centered_f32 = x_n - dc_estimate_lpf_state;
            let hpf_out = hpf_filter.process(centered_f32);
            let lpf_out = lpf_filter.process(hpf_out);

            // Kalman filter update
            let p_k_minus = kalman_p + KALMAN_Q;
            let z_k = lpf_out; // Measurement
            let k_k = p_k_minus / (p_k_minus + KALMAN_R); // Kalman Gain
            kalman_x_hat = kalman_x_hat + k_k * (z_k - kalman_x_hat); // Update estimate
            kalman_p = (1.0 - k_k) * p_k_minus; // Update error covariance

            if (i + 1) % (PRE_ROLL_SAMPLES / 4) == 0 && PRE_ROLL_SAMPLES >= 4 {
                debug!("Pre-roll: {}/{}", i + 1, PRE_ROLL_SAMPLES);
            }
        }
        let pre_roll_duration = pre_roll_start_time.elapsed();
        info!(
            "Pre-roll complete. Took {=u64} us. Filters should be settled.",
            pre_roll_duration.as_micros()
        );
        // --- End Pre-roll Loop ---

        info!("Starting {=u64} second recording...", RECORD_DURATION_SECS);
        let start_time = Instant::now();
        let record_duration = Duration::from_secs(RECORD_DURATION_SECS);
        let mut buffer_idx: usize = 0;
        let mut sample_count: u64 = 0;

        // Recording loop
        while Instant::now() - start_time < record_duration {
            // 1. Sample ADC
            let x_n = adc.read(&mut mic_pin) as f32;

            // --- Signal Processing Steps (States are now settled from pre-roll) ---
            dc_estimate_lpf_state =
                DC_ESTIMATE_LPF_ALPHA * x_n + (1.0 - DC_ESTIMATE_LPF_ALPHA) * dc_estimate_lpf_state;
            let centered_f32 = x_n - dc_estimate_lpf_state;
            let hpf_out = hpf_filter.process(centered_f32);
            let lpf_out = lpf_filter.process(hpf_out);
            let p_k_minus = kalman_p + KALMAN_Q;
            let z_k = lpf_out;
            let k_k = p_k_minus / (p_k_minus + KALMAN_R);
            kalman_x_hat = kalman_x_hat + k_k * (z_k - kalman_x_hat);
            kalman_p = (1.0 - k_k) * p_k_minus;
            let scaled_f32 = kalman_x_hat * SCALING_FACTOR;
            let clamped_f32 = scaled_f32.max(I16_MIN_F32).min(I16_MAX_F32);
            let processed_i16 = clamped_f32 as i16;

            sample_count += 1;

            // --- Store in Buffer ---
            if buffer_idx < OUTPUT_SAMPLES_PER_CHUNK {
                output_buffer[buffer_idx] = processed_i16;
                buffer_idx += 1;
            }

            // --- Send Buffer When Full ---
            if buffer_idx >= OUTPUT_SAMPLES_PER_CHUNK {
                let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer);
                match uart.blocking_write(data_bytes) {
                    Ok(()) => {}
                    Err(e) => {
                        warn!("UART write error: {:?}", e);
                    }
                }
                buffer_idx = 0;
                Timer::after_ticks(0).await;
            }
        } // End of recording loop
        let end_time = Instant::now();

        // --- Sample Rate Estimation ---
        let elapsed_duration = end_time - start_time;
        let elapsed_micros = elapsed_duration.as_micros();

        if elapsed_micros > 0 && sample_count > 0 {
            let estimated_rate = (sample_count as f64 * 1_000_000.0) / elapsed_micros as f64;
            info!(
                "Recording finished. Samples: {=u64}, Duration: {=u64} us",
                sample_count, elapsed_micros
            );
            info!("Estimated Sample Rate: {=f64} Hz", estimated_rate);

            let rate_diff = fabsf(estimated_rate as f32 - SAMPLE_RATE_HZ);
            if rate_diff > SAMPLE_RATE_HZ * 0.10 {
                warn!(
                    "Actual rate differs significantly (>10%) from assumed rate ({=f32} Hz)! Filter tuning may be inaccurate.",
                    SAMPLE_RATE_HZ
                );
                warn!(
                    "Consider updating SAMPLE_RATE_HZ to ~{=f64} Hz and recompiling.",
                    estimated_rate
                );
            }
        } else {
            warn!(
                "Recording finished. Could not estimate sample rate (duration or count was zero)."
            );
        }
        // --- End Sample Rate Estimation ---

        // Send any remaining data
        if buffer_idx > 0 {
            warn!(
                "Sending remaining {=usize} i16 values from buffer...",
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

        info!("Waiting for button release...");
        wait_for_button_release(&button).await;
        info!("Button released. Ready for next press.");
        Timer::after_millis(100).await;
    }
}
