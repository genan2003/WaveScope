#![no_std]
#![no_main]

use defmt::{debug, info, warn};
use embassy_executor::Spawner;
use embassy_stm32::adc::{Adc, SampleTime};
use embassy_stm32::gpio::{Input, OutputType, Pull};
use embassy_stm32::peripherals::{TIM1, USB_OTG_FS};
use embassy_stm32::time::Hertz;
use embassy_stm32::usb::{Driver as Stm32UsbDriver, InterruptHandler as UsbInterruptHandler};
use embassy_stm32::{Config as GlobalConfig, bind_interrupts};

use embassy_stm32::time::khz;
use embassy_stm32::timer::Channel as PwmChannel;
use embassy_stm32::timer::simple_pwm::{PwmPin, SimplePwm};

use embassy_usb::driver::Endpoint as UsbEndpointTrait;
use embassy_usb::driver::EndpointIn;
use embassy_usb::{Builder as UsbBuilder, Config as UsbDeviceConfig};
use static_cell::StaticCell;

use {defmt_rtt as _, panic_probe as _};

use bytemuck;
use embassy_time::{Delay, Duration, Instant, Timer};
use libm::{cosf, fabsf, sinf};

// --- Configuration Constants ---
const OUTPUT_SAMPLES_PER_CHUNK: usize = 32;
const RECORD_DURATION_SECS: u64 = 10;
const PRE_ROLL_SAMPLES: usize = 2048;

// --- Filter Configuration ---
const SAMPLE_RATE_HZ: f32 = 17174.0; //before was 20383.0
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
const LPF_CUTOFF_NOISE_HZ: f32 = 2000.0;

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

const NOISE_GATE_ENABLED: bool = true;
const NOISE_GATE_ATTENUATION_FACTOR: f32 = 0.05;

const DEBUG_DELAY_MS_AFTER_CHUNK: u64 = 0;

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
    fn new(coeffs: BiquadCoeffs) -> Self {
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

bind_interrupts!(struct Irqs {
    OTG_FS => UsbInterruptHandler<USB_OTG_FS>;
});

const DEVICE_INTERFACE_GUIDS: &[&str] = &["{AFB9A6FB-30BA-44BC-9232-806CFC8753CC}"];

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
                "Button states: Process (PC3) is_high = {}, Raw (PC0) is_high = {}",
                process_high, raw_high
            );
        }
        counter = counter.wrapping_add(1);
        if process_high {
            debug!("Process Button (PC3) pressed!");
            return ButtonChoice::Process;
        }
        if raw_high {
            debug!("Raw Button (PC0) pressed!");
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

#[embassy_executor::task]
async fn usb_task_runner(
    mut usb: embassy_usb::UsbDevice<'static, Stm32UsbDriver<'static, USB_OTG_FS>>,
) {
    info!("USB task started");
    usb.run().await;
    info!("USB task ended");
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
async fn main(spawner: Spawner) {
    info!(
        "Starting Dual-Mode USB Audio Recorder. Assumed Sample Rate: {=f32} Hz",
        SAMPLE_RATE_HZ
    );
    if DEBUG_DELAY_MS_AFTER_CHUNK > 0 {
        warn!(
            "DEBUG MODE: Artificial delay of {=u64}ms inserted after each USB chunk sent!",
            DEBUG_DELAY_MS_AFTER_CHUNK
        );
    }
    if NOISE_GATE_ENABLED && VAD_ENABLED {
        info!(
            "Noise Gate is ENABLED for processed audio during non-speech periods. Attenuation: {=f32}",
            NOISE_GATE_ATTENUATION_FACTOR
        );
    }

    let mut sys_config = GlobalConfig::default();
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
        sys_config.rcc.mux.clk48sel = mux::Clk48sel::PLL1_Q;
    }
    let p = embassy_stm32::init(sys_config);
    info!("Clocks configured for USB");

    // --- LED PWM Setup using SimplePwm with TIM1 ---
    // Blue LED (Processed) on PE9 (TIM1_CH1)
    // Red LED (Raw) on PE11 (TIM1_CH2)

    let blue_led_pwm_pin = PwmPin::new_ch1(p.PE9, OutputType::PushPull);
    let red_led_pwm_pin = PwmPin::new_ch2(p.PE11, OutputType::PushPull);

    let mut pwm_leds = SimplePwm::new(
        p.TIM1,
        Some(blue_led_pwm_pin),
        Some(red_led_pwm_pin),
        None,
        None,
        khz(1),
        Default::default(),
    );

    let max_duty = pwm_leds.get_max_duty();

    pwm_leds.enable(PwmChannel::Ch1);
    pwm_leds.enable(PwmChannel::Ch2);

    pwm_leds.set_duty(PwmChannel::Ch1, 0);
    pwm_leds.set_duty(PwmChannel::Ch2, 0);

    info!(
        "Blue LED (Processed) PWM on PE9 (TIM1_CH1), Max Duty: {}",
        max_duty
    );
    info!(
        "Red LED (Raw) PWM on PE11 (TIM1_CH2), Max Duty: {}",
        max_duty
    );

    static EP_OUT_BUFFER: StaticCell<[u8; 256]> = StaticCell::new();
    static CONFIG_DESCRIPTOR: StaticCell<[u8; 256]> = StaticCell::new();
    static BOS_DESCRIPTOR: StaticCell<[u8; 256]> = StaticCell::new();
    static MSOS_DESCRIPTOR: StaticCell<[u8; 256]> = StaticCell::new();
    static CONTROL_BUF: StaticCell<[u8; 128]> = StaticCell::new();

    let ep_out_buffer_val = EP_OUT_BUFFER.init([0u8; 256]);
    let mut usb_stm_config = embassy_stm32::usb::Config::default();
    usb_stm_config.vbus_detection = false;

    let driver = Stm32UsbDriver::new_fs(
        p.USB_OTG_FS,
        Irqs,
        p.PA12,
        p.PA11,
        ep_out_buffer_val,
        usb_stm_config,
    );
    let mut usb_device_config = UsbDeviceConfig::new(0xc0de, 0xcafe);
    usb_device_config.manufacturer = Some("EmbassyAudioRecorder");
    usb_device_config.product = Some("STM32F7 USB Mic Streamer");
    usb_device_config.serial_number = Some("E767ZI-001");
    usb_device_config.max_power = 100;
    usb_device_config.max_packet_size_0 = 64;

    let config_descriptor_val = CONFIG_DESCRIPTOR.init([0; 256]);
    let bos_descriptor_val = BOS_DESCRIPTOR.init([0; 256]);
    let msos_descriptor_val = MSOS_DESCRIPTOR.init([0; 256]);
    let control_buf_val = CONTROL_BUF.init([0; 128]);

    let mut builder = UsbBuilder::new(
        driver,
        usb_device_config,
        config_descriptor_val,
        bos_descriptor_val,
        msos_descriptor_val,
        control_buf_val,
    );

    builder.msos_descriptor(embassy_usb::msos::windows_version::WIN8_1, 0);
    builder.msos_feature(embassy_usb::msos::CompatibleIdFeatureDescriptor::new(
        "WINUSB", "",
    ));
    builder.msos_feature(embassy_usb::msos::RegistryPropertyFeatureDescriptor::new(
        "DeviceInterfaceGUIDs",
        embassy_usb::msos::PropertyData::RegMultiSz(DEVICE_INTERFACE_GUIDS),
    ));

    let audio_stream_string_idx = builder.string();

    let mut func = builder.function(0xFF, 0x00, 0x00);
    let mut iface = func.interface();
    let mut alt_setting = iface.alt_setting(0xFF, 0x00, 0x00, Some(audio_stream_string_idx));
    let mut audio_ep_in = alt_setting.endpoint_bulk_in(64);
    drop(func);

    let usb_device = builder.build();
    spawner
        .spawn(usb_task_runner(usb_device))
        .expect("Failed to spawn USB task");
    info!("USB stack initialized. Waiting for host connection (approx 1.5s)...");
    Timer::after_millis(1500).await;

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
    adc.set_sample_time(SampleTime::CYCLES84);
    let mut mic_pin = p.PA3;

    let button_process = Input::new(p.PC3, Pull::Down);
    let button_raw = Input::new(p.PC0, Pull::Down);
    info!("Peripherals Initialized. Process Button: PC3, Raw Button: PC0. ADC SampleTime set.");

    let mut output_buffer = [0i16; OUTPUT_SAMPLES_PER_CHUNK];
    let mut dc_estimate_lpf_state: f32 = 0.0;
    let mut hpf_filter = BiquadFilter::new(if VAD_ENABLED && ADAPTIVE_HPF_ENABLED {
        hpf_coeffs_noise
    } else {
        hpf_coeffs_static
    });
    let mut lpf_filter = BiquadFilter::new(if VAD_ENABLED && ADAPTIVE_LPF_ENABLED {
        lpf_coeffs_noise
    } else {
        lpf_coeffs_static
    });
    let mut kalman_x_hat: f32 = 0.0;
    let mut kalman_p: f32 = 1.0;

    loop {
        info!("Waiting for PROCESS button (PC3) or RAW button (PC0)...");
        pwm_leds.set_duty(PwmChannel::Ch1, 0);
        pwm_leds.set_duty(PwmChannel::Ch2, 0);

        audio_ep_in.wait_enabled().await;
        info!("USB Host is ready.");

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
        let record_duration = Duration::from_secs(RECORD_DURATION_SECS);
        let record_duration_total_millis = record_duration.as_millis() as u64;

        if !is_raw_mode {
            // PROCESSED PATH
            info!("PROCESS button confirmed. Starting processed recording pre-roll...");
            pwm_leds.set_duty(PwmChannel::Ch2, 0);
            pwm_leds.set_duty(PwmChannel::Ch1, max_duty);
            info!("Blue LED (Processed PE9) ON at full intensity");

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
                hpf_filter = BiquadFilter::new(TARGET_HPF_COEFFS);
                lpf_filter = BiquadFilter::new(TARGET_LPF_COEFFS);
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
                        let tc = TARGET_HPF_COEFFS;
                        hpf_filter.b0 =
                            hpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b0 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b1 =
                            hpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b2 =
                            hpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b2 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a1 =
                            hpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a2 =
                            hpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a2 * COEFF_SMOOTH_ALPHA;
                    }
                    if ADAPTIVE_LPF_ENABLED && VAD_ENABLED {
                        let tc = TARGET_LPF_COEFFS;
                        lpf_filter.b0 =
                            lpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b0 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b1 =
                            lpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b2 =
                            lpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b2 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a1 =
                            lpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a2 =
                            lpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a2 * COEFF_SMOOTH_ALPHA;
                    }
                }
                let hpf_out_preroll = hpf_filter.process(centered_f32);
                let lpf_out_preroll = lpf_filter.process(hpf_out_preroll);
                let x_hat_minus_k_preroll = kalman_x_hat;
                let p_minus_k_preroll = kalman_p + KALMAN_Q_BASE;
                let innovation_preroll = lpf_out_preroll - x_hat_minus_k_preroll;
                let mut current_kalman_r_preroll = KALMAN_R_FIXED;
                if ADAPTIVE_KALMAN_R_ENABLED {
                    unsafe {
                        INNOVATION_VARIANCE_ESTIMATE = (1.0 - INNOVATION_ALPHA)
                            * INNOVATION_VARIANCE_ESTIMATE
                            + INNOVATION_ALPHA * innovation_preroll * innovation_preroll;
                        if INNOVATION_VARIANCE_ESTIMATE > INNOVATION_VAR_HIGH_THRESH {
                            current_kalman_r_preroll = KALMAN_R_MAX;
                        } else if INNOVATION_VARIANCE_ESTIMATE < INNOVATION_VAR_LOW_THRESH {
                            current_kalman_r_preroll = KALMAN_R_MIN;
                        } else {
                            current_kalman_r_preroll = KALMAN_R_FIXED;
                        }
                    }
                }
                let k_k_preroll =
                    p_minus_k_preroll / (p_minus_k_preroll + current_kalman_r_preroll);
                kalman_x_hat = x_hat_minus_k_preroll + k_k_preroll * innovation_preroll;
                kalman_p = (1.0 - k_k_preroll) * p_minus_k_preroll;
                if (i + 1) % (PRE_ROLL_SAMPLES / 4) == 0 && PRE_ROLL_SAMPLES >= 4 {
                    debug!(
                        "Pre-roll: {}/{}, VAD Speech: {=bool}, K_R_adj: {=f32}",
                        i + 1,
                        PRE_ROLL_SAMPLES,
                        unsafe { VAD_IS_SPEECH },
                        current_kalman_r_preroll
                    );
                }
            }
            let pre_roll_duration_timer = pre_roll_start_time.elapsed();
            info!(
                "Pre-roll complete. Took {=u64} us. Final VAD Speech: {=bool}, NoiseEst: {=f32}, Energy: {=f32}",
                pre_roll_duration_timer.as_micros(),
                unsafe { VAD_IS_SPEECH },
                unsafe { VAD_NOISE_LEVEL_ESTIMATE },
                unsafe { VAD_CURRENT_ENERGY }
            );

            info!(
                "Starting {=u64} second PROCESSED recording...",
                RECORD_DURATION_SECS
            );
            let start_time = Instant::now();
            let mut buffer_idx: usize = 0;
            let mut sample_count: u64 = 0;

            'processed_loop: loop {
                let current_time_loop = Instant::now();
                let elapsed_since_start = current_time_loop - start_time;
                if elapsed_since_start >= record_duration {
                    break 'processed_loop;
                }

                if record_duration_total_millis > 0 {
                    let elapsed_millis = elapsed_since_start.as_millis() as u64;
                    let progress = elapsed_millis as f32 / record_duration_total_millis as f32;
                    let intensity_factor = (1.0 - progress).max(0.0).min(1.0);
                    let current_duty_blue = (intensity_factor * max_duty as f32) as u32;
                    pwm_leds.set_duty(PwmChannel::Ch1, current_duty_blue);
                } else {
                    pwm_leds.set_duty(PwmChannel::Ch1, 0);
                }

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
                        let tc = TARGET_HPF_COEFFS;
                        hpf_filter.b0 =
                            hpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b0 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b1 =
                            hpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.b2 =
                            hpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b2 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a1 =
                            hpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a1 * COEFF_SMOOTH_ALPHA;
                        hpf_filter.a2 =
                            hpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a2 * COEFF_SMOOTH_ALPHA;
                    }
                    if ADAPTIVE_LPF_ENABLED && VAD_ENABLED {
                        let tc = TARGET_LPF_COEFFS;
                        lpf_filter.b0 =
                            lpf_filter.b0 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b0 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b1 =
                            lpf_filter.b1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.b2 =
                            lpf_filter.b2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.b2 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a1 =
                            lpf_filter.a1 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a1 * COEFF_SMOOTH_ALPHA;
                        lpf_filter.a2 =
                            lpf_filter.a2 * (1.0 - COEFF_SMOOTH_ALPHA) + tc.a2 * COEFF_SMOOTH_ALPHA;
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
                            current_kalman_r = KALMAN_R_MAX;
                        } else if INNOVATION_VARIANCE_ESTIMATE < INNOVATION_VAR_LOW_THRESH {
                            current_kalman_r = KALMAN_R_MIN;
                        } else {
                            current_kalman_r = KALMAN_R_FIXED;
                        }
                    }
                }
                let k_k = p_minus_k / (p_minus_k + current_kalman_r);
                kalman_x_hat = x_hat_minus_k + k_k * innovation;
                kalman_p = (1.0 - k_k) * p_minus_k;
                let mut final_sample_f32 = kalman_x_hat;
                if NOISE_GATE_ENABLED && VAD_ENABLED && unsafe { !VAD_IS_SPEECH } {
                    final_sample_f32 *= NOISE_GATE_ATTENUATION_FACTOR;
                }
                let scaled_f32 = final_sample_f32 * SCALING_FACTOR;
                let clamped_f32 = scaled_f32.max(I16_MIN_F32).min(I16_MAX_F32);
                let processed_i16 = clamped_f32 as i16;

                sample_count += 1;
                if buffer_idx < OUTPUT_SAMPLES_PER_CHUNK {
                    output_buffer[buffer_idx] = processed_i16;
                    buffer_idx += 1;
                }
                if buffer_idx >= OUTPUT_SAMPLES_PER_CHUNK {
                    let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer);
                    match audio_ep_in.write(data_bytes).await {
                        Ok(()) => {}
                        Err(embassy_usb::driver::EndpointError::BufferOverflow) => {
                            warn!("USB write error (Processed): BufferOverflow.");
                        }
                        Err(embassy_usb::driver::EndpointError::Disabled) => {
                            defmt::error!("USB write error (Processed): EndpointDisabled.");
                            break 'processed_loop;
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
                    if DEBUG_DELAY_MS_AFTER_CHUNK > 0 {
                        Timer::after_millis(DEBUG_DELAY_MS_AFTER_CHUNK).await;
                    }
                }
            }
            let end_time_processed = Instant::now();
            let elapsed_duration_processed = end_time_processed - start_time;
            let elapsed_micros = elapsed_duration_processed.as_micros();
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
                        "Actual rate ({=f64} Hz) differs by {=f32}% from assumed rate ({=f32} Hz)!",
                        estimated_rate, rate_diff_percent, SAMPLE_RATE_HZ
                    );
                }
            } else {
                warn!("PROCESSED Recording finished. Could not estimate sample rate.");
            }
            if buffer_idx > 0 {
                warn!(
                    "Sending remaining {=usize} PROCESSED i16 values from buffer...",
                    buffer_idx
                );
                let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer[0..buffer_idx]);
                match audio_ep_in.write(data_bytes).await {
                    Ok(()) => {}
                    Err(e) => {
                        warn!("USB write error on final PROCESSED chunk: {:?}", e);
                    }
                }
            }

            pwm_leds.set_duty(PwmChannel::Ch1, 0);
            info!("Blue LED (Processed PE9) OFF");
        } else {
            // RAW AUDIO PATH
            info!(
                "RAW button confirmed. Starting {=u64} second RAW recording...",
                RECORD_DURATION_SECS
            );
            pwm_leds.set_duty(PwmChannel::Ch1, 0);
            pwm_leds.set_duty(PwmChannel::Ch2, max_duty);
            info!("Red LED (Raw PE11) ON at full intensity");

            let start_time = Instant::now();
            let mut buffer_idx: usize = 0;
            let mut sample_count: u64 = 0;
            let mut raw_dc_estimate: f32 = initial_sample_u16 as f32;

            'raw_loop: loop {
                let current_time_loop = Instant::now();
                let elapsed_since_start = current_time_loop - start_time;
                if elapsed_since_start >= record_duration {
                    break 'raw_loop;
                }

                if record_duration_total_millis > 0 {
                    let elapsed_millis = elapsed_since_start.as_millis() as u64;
                    let progress = elapsed_millis as f32 / record_duration_total_millis as f32;
                    let intensity_factor = (1.0 - progress).max(0.0).min(1.0);
                    let current_duty_red = (intensity_factor * max_duty as f32) as u32;
                    pwm_leds.set_duty(PwmChannel::Ch2, current_duty_red);
                } else {
                    pwm_leds.set_duty(PwmChannel::Ch2, 0);
                }

                let adc_val_u16 = adc.read(&mut mic_pin);
                raw_dc_estimate = DC_ESTIMATE_LPF_ALPHA * (adc_val_u16 as f32)
                    + (1.0 - DC_ESTIMATE_LPF_ALPHA) * raw_dc_estimate;
                let centered_raw_f32 = adc_val_u16 as f32 - raw_dc_estimate;
                let raw_i16 = centered_raw_f32.clamp(I16_MIN_F32, I16_MAX_F32) as i16;

                sample_count += 1;
                if buffer_idx < OUTPUT_SAMPLES_PER_CHUNK {
                    output_buffer[buffer_idx] = raw_i16;
                    buffer_idx += 1;
                }
                if buffer_idx >= OUTPUT_SAMPLES_PER_CHUNK {
                    let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer);
                    match audio_ep_in.write(data_bytes).await {
                        Ok(()) => {}
                        Err(embassy_usb::driver::EndpointError::BufferOverflow) => {
                            warn!("RAW USB write error: BufferOverflow.");
                        }
                        Err(embassy_usb::driver::EndpointError::Disabled) => {
                            defmt::error!("RAW USB write error: EndpointDisabled.");
                            break 'raw_loop;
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
                    if DEBUG_DELAY_MS_AFTER_CHUNK > 0 {
                        Timer::after_millis(DEBUG_DELAY_MS_AFTER_CHUNK).await;
                    }
                }
            }
            let end_time_raw = Instant::now();
            let elapsed_duration_raw = end_time_raw - start_time;
            let elapsed_micros = elapsed_duration_raw.as_micros();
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
                warn!("RAW Recording finished. Could not estimate sample rate.");
            }
            if buffer_idx > 0 {
                warn!(
                    "Sending remaining {=usize} RAW i16 values from buffer...",
                    buffer_idx
                );
                let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer[0..buffer_idx]);
                match audio_ep_in.write(data_bytes).await {
                    Ok(()) => {}
                    Err(e) => {
                        warn!("USB write error on final RAW chunk: {:?}", e);
                    }
                }
            }

            pwm_leds.set_duty(PwmChannel::Ch2, 0);
            info!("Red LED (Raw PE11) OFF");
        }

        info!("Waiting for {:?} button release...", button_choice);
        wait_for_button_release(pressed_button_ref).await;
        info!("Button released. Ready for next press.");
        Timer::after_millis(100).await;
    }
}
