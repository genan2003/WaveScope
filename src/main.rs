#![no_std]
#![no_main]

use defmt::{debug, info, warn};
use embassy_executor::Spawner;
use embassy_stm32::adc::{Adc, SampleTime};
use embassy_stm32::dma::NoDma;
use embassy_stm32::gpio::{Input, Level, Pull}; // Keep Level if used elsewhere
use embassy_stm32::time::Hertz;
use embassy_stm32::usart::{Config as UsartConfig, InterruptHandler, Uart};
use embassy_stm32::{Config, bind_interrupts, peripherals};

use {defmt_rtt as _, panic_probe as _};

use embassy_time::{Delay, Duration, Instant, Timer};

use bytemuck;

// --- Configuration Constants ---

const SAMPLES_PER_CHUNK: usize = 32;

const BUFFER_U16_SIZE: usize = SAMPLES_PER_CHUNK * 2;
const RECORD_DURATION_SECS: u64 = 10;

const LPF_ALPHA: f32 = 0.1;

// --- Interrupt Binding ---
bind_interrupts!(struct Irqs {
    USART3 => InterruptHandler<peripherals::USART3>;
});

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
    info!("Starting LPF MAX4466 UART Recorder (PC13 Pull::Down)");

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
    info!("ADC Initialized");

    let button = Input::new(p.PC13, Pull::Down);
    info!("Button Initialized on PC13 with Pull::Down");

    let mut usart_config = UsartConfig::default();
    usart_config.baudrate = 2_000_000;
    let mut uart = Uart::new(p.USART3, p.PD9, p.PD8, Irqs, NoDma, NoDma, usart_config).unwrap();
    info!("UART Initialized on USART3 (PD8 TX, PD9 RX)");

    // --- Main Application Loop ---
    let mut audio_buffer = [0u16; BUFFER_U16_SIZE];
    let mut last_filtered_sample: f32 = 0.0;

    loop {
        info!("Waiting for button press (PC13 - expecting HIGH)...");
        wait_for_button_press(&button).await;
        info!("Button pressed!");

        // --- Filter Initialization ---
        let initial_sample = adc.read(&mut mic_pin);
        last_filtered_sample = initial_sample as f32;
        info!("Filter initialized with first sample: {}", initial_sample);

        Timer::after_millis(50).await;
        if button.is_low() {
            info!("Debounce detected release, waiting again.");
            continue;
        }

        info!(
            "Starting {} second recording (Raw+LPF) -> UART...",
            RECORD_DURATION_SECS
        );
        let start_time = Instant::now();
        let record_duration = Duration::from_secs(RECORD_DURATION_SECS);
        let mut buffer_idx: usize = 0;

        // Recording loop
        while Instant::now() - start_time < record_duration {
            // --- Sample and Filter ---
            let raw_sample_u16 = adc.read(&mut mic_pin);
            let raw_sample_f32 = raw_sample_u16 as f32;

            let current_filtered_f32 =
                LPF_ALPHA * raw_sample_f32 + (1.0 - LPF_ALPHA) * last_filtered_sample;

            let filtered_sample_u16 = current_filtered_f32.max(0.0).min(4095.0) as u16;

            last_filtered_sample = current_filtered_f32;

            // --- Store in Buffer (Interleaved) ---
            if buffer_idx < BUFFER_U16_SIZE {
                audio_buffer[buffer_idx] = raw_sample_u16; // Store raw
                audio_buffer[buffer_idx + 1] = filtered_sample_u16; // Store filtered
                buffer_idx += 2; // Move to next pair
            }

            // --- Send Buffer When Full ---
            if buffer_idx >= BUFFER_U16_SIZE {
                let data_bytes: &[u8] = bytemuck::cast_slice(&audio_buffer);
                match uart.blocking_write(data_bytes) {
                    Ok(()) => {} // Chunk sent
                    Err(e) => {
                        warn!("UART write error: {:?}", e);
                    }
                }
                buffer_idx = 0;
                Timer::after_ticks(0).await;
            }
        }

        // Send any remaining data in the buffer if loop finished by time
        if buffer_idx > 0 {
            warn!("Sending remaining {} u16 values from buffer...", buffer_idx);
            // Slice the buffer to only send the valid data
            let data_bytes: &[u8] = bytemuck::cast_slice(&audio_buffer[0..buffer_idx]);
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
