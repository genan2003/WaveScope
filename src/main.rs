#![no_std]
#![no_main]

use defmt::{debug, info, warn};
use embassy_executor::Spawner;
use embassy_stm32::adc::{Adc, SampleTime};
use embassy_stm32::dma::NoDma;
use embassy_stm32::gpio::{Input, Level, Pull};
use embassy_stm32::time::Hertz;
use embassy_stm32::usart::{Config as UsartConfig, InterruptHandler, Uart};
use embassy_stm32::{Config, bind_interrupts, peripherals};

use {defmt_rtt as _, panic_probe as _};

use embassy_time::{Delay, Duration, Instant, Timer};

use bytemuck;

// --- Configuration Constants ---
const OUTPUT_SAMPLES_PER_CHUNK: usize = 64;
const RECORD_DURATION_SECS: u64 = 10;

// --- Filter & Processing Coefficients ---

// --- TUNED Kalman Filter Parameters ---
// Decrease Q significantly to enforce more smoothness
const KALMAN_Q: f32 = 0.0005;
// Increase R significantly to distrust noisy measurements more
const KALMAN_R: f32 = 80.0;
// --- End of Tuned Parameters ---

const DC_ESTIMATE_LPF_ALPHA: f32 = 0.001;
const SCALING_FACTOR: f32 = 16.0;
const I16_MAX_F32: f32 = 32767.0;
const I16_MIN_F32: f32 = -32768.0;

// --- Interrupt Binding ---
bind_interrupts!(struct Irqs {
    USART3 => InterruptHandler<peripherals::USART3>;
});

// --- Button Helper Functions (Pull::Down / is_high) ---
async fn wait_for_button_press(button: &Input<'_>) {
    let mut counter: i32 = 0;
    loop {
        let is_high = button.is_high();
        if counter % 100 == 0 {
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
    info!("Starting Kalman Filter (Tuned) MAX4466 UART Recorder");

    // --- Clock Configuration (Using HSE Bypass) ---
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

    // --- Peripheral Initialization ---
    let mut delay = Delay;
    let mut adc = Adc::new(p.ADC1, &mut delay);
    adc.set_sample_time(SampleTime::CYCLES15);
    let mut mic_pin = p.PA3;
    let button = Input::new(p.PC13, Pull::Down);
    let mut usart_config = UsartConfig::default();
    usart_config.baudrate = 2_000_000;
    let mut uart = Uart::new(p.USART3, p.PD9, p.PD8, Irqs, NoDma, NoDma, usart_config).unwrap();
    info!(
        "Peripherals Initialized (ADC, Button PC13 Pull::Down, UART3 @ {})",
        usart_config.baudrate
    );

    // --- Main Application Loop ---
    let mut output_buffer = [0i16; OUTPUT_SAMPLES_PER_CHUNK];
    let mut dc_estimate_lpf_state: f32 = 0.0;
    let mut kalman_x_hat: f32 = 0.0;
    let mut kalman_p: f32 = 1.0;

    loop {
        info!("Waiting for button press (PC13 - expecting HIGH)...");
        wait_for_button_press(&button).await;
        info!("Button pressed!");

        // --- Filter/Processing State Initialization ---
        let initial_sample_u16 = adc.read(&mut mic_pin);
        let initial_sample_f32 = initial_sample_u16 as f32;
        dc_estimate_lpf_state = initial_sample_f32;
        kalman_x_hat = initial_sample_f32;
        kalman_p = 1.0;
        info!(
            "Processing state initialized with first sample: {}",
            initial_sample_u16
        );

        Timer::after_millis(50).await;
        if button.is_low() {
            info!("Debounce detected release, waiting again.");
            continue;
        }

        info!(
            "Starting {} second recording (Tuned Kalman i16) -> UART...",
            RECORD_DURATION_SECS
        ); // Updated message
        let start_time = Instant::now();
        let record_duration = Duration::from_secs(RECORD_DURATION_SECS);
        let mut buffer_idx: usize = 0;

        // Recording loop
        while Instant::now() - start_time < record_duration {
            let z_k = adc.read(&mut mic_pin) as f32;

            // --- Kalman Filter Step ---
            // 2. Prediction
            let p_k_minus = kalman_p + KALMAN_Q; // Use the new tuned Q

            // 3. Update
            let k_k = p_k_minus / (p_k_minus + KALMAN_R); // Use the new tuned R
            kalman_x_hat = kalman_x_hat + k_k * (z_k - kalman_x_hat);
            kalman_p = (1.0 - k_k) * p_k_minus;

            // --- Post-Kalman Processing ---
            // 4. Estimate DC Offset (Slow LPF on *Raw* Input z_k)
            dc_estimate_lpf_state =
                DC_ESTIMATE_LPF_ALPHA * z_k + (1.0 - DC_ESTIMATE_LPF_ALPHA) * dc_estimate_lpf_state;

            // 5. Remove Estimated DC Offset from Kalman Output
            let centered_f32 = kalman_x_hat - dc_estimate_lpf_state;

            // 6. Apply Scaling (Digital Gain)
            let scaled_f32 = centered_f32 * SCALING_FACTOR;

            // 7. Clamp to i16 range
            let clamped_f32 = scaled_f32.max(I16_MIN_F32).min(I16_MAX_F32);

            // 8. Cast to i16
            let processed_i16 = clamped_f32 as i16;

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
                        warn!("UART write error: {:?}", e); /* break; */
                    }
                }
                buffer_idx = 0;
                Timer::after_ticks(0).await;
            }
        }

        if buffer_idx > 0 {
            warn!("Sending remaining {} i16 values from buffer...", buffer_idx);
            let data_bytes: &[u8] = bytemuck::cast_slice(&output_buffer[0..buffer_idx]);
            match uart.blocking_write(data_bytes) {
                Ok(()) => {}
                Err(e) => {
                    warn!("UART write error on final chunk: {:?}", e);
                }
            }
        }

        info!("Recording finished.");
        info!("Waiting for button release (expecting LOW)...");
        wait_for_button_release(&button).await;
        info!("Button released. Ready for next press.");
        Timer::after_millis(100).await;
    }
}
