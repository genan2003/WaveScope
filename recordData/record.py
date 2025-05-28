import usb.core
import usb.util
import usb.backend.libusb1 
import time
import numpy as np
import matplotlib.pyplot as plt
import wave
import datetime
import os

USB_VID = 0xc0de
USB_PID = 0xcafe

FIRMWARE_SAMPLE_RATE_HZ = 17174.0  
FIRMWARE_RECORD_DURATION_SECS = 20  


FIRMWARE_CHUNK_SAMPLES = 32  
FIRMWARE_CHUNK_BYTES = FIRMWARE_CHUNK_SAMPLES * 2  


TOTAL_SAMPLES_EXPECTED = int(FIRMWARE_SAMPLE_RATE_HZ * FIRMWARE_RECORD_DURATION_SECS)
TOTAL_BYTES_EXPECTED = TOTAL_SAMPLES_EXPECTED * 2
TARGET_DATA_RATE_BPS = FIRMWARE_SAMPLE_RATE_HZ * 2  

# --- libusb DLL Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LIBUSB_DLL_NAME = "libusb-1.0.dll"
LIBUSB_DLL_PATH = os.path.join(SCRIPT_DIR, LIBUSB_DLL_NAME)


def get_libusb_backend():
    print(f"Attempting to load libusb backend using DLL: {LIBUSB_DLL_PATH}")
    try:
        backend = usb.backend.libusb1.get_backend(
            find_library=lambda x: LIBUSB_DLL_PATH if os.path.exists(LIBUSB_DLL_PATH) else None)
        if backend:
            print("libusb1 backend loaded successfully.")
        else:
            print(f"Failed to load libusb1 backend. '{LIBUSB_DLL_NAME}' not found or incompatible at specified path.")
        return backend
    except Exception as e:
        print(f"Error getting libusb1 backend: {e}")
        return None


def find_usb_device_with_backend(backend):
    if not backend:
        print("No backend provided to find_usb_device_with_backend.")
        return None
    try:
        print(f"Py: Searching for device VID={USB_VID:04X}, PID={USB_PID:04X}")
        dev = usb.core.find(idVendor=USB_VID, idProduct=USB_PID, backend=backend)
        return dev
    except usb.core.NoBackendError:
        print("Py: NoBackendError during usb.core.find. This is unexpected if backend was loaded.")
        return None
    except Exception as e:
        print(f"Py: Error finding USB device with backend: {e}")
        return None


def main():
    print("--- USB Audio Receiver ---")
    print(f"Expected STM32 Sample Rate: {FIRMWARE_SAMPLE_RATE_HZ} Hz")
    print(f"Expected STM32 Record Duration: {FIRMWARE_RECORD_DURATION_SECS} seconds")
    print(f"Expected Total Samples from STM32: {TOTAL_SAMPLES_EXPECTED} ({TOTAL_BYTES_EXPECTED} bytes)")
    print(f"Python will read chunks of: {FIRMWARE_CHUNK_BYTES} bytes ({FIRMWARE_CHUNK_SAMPLES} samples)")
    print(f"Looking for '{LIBUSB_DLL_NAME}' in script directory: {SCRIPT_DIR}")

    if not os.path.exists(LIBUSB_DLL_PATH):
        print(f"CRITICAL ERROR: '{LIBUSB_DLL_NAME}' not found at '{LIBUSB_DLL_PATH}'.")
        return

    backend = get_libusb_backend()
    if not backend:
        print("Could not initialize USB backend. Exiting.")
        return

    dev = None
    while dev is None:
        dev = find_usb_device_with_backend(backend)
        if dev is None:
            print("Py: Device not found. Retrying in 2s...")
            time.sleep(2)
        else:
            print(f"Py: Device found: {dev.manufacturer} - {dev.product} (Serial: {dev.serial_number})")

    interface_number = 0
    ep_in = None  

    try:
        if dev.is_kernel_driver_active(interface_number):
            print(f"Py: Detaching kernel driver from interface {interface_number}.")
            dev.detach_kernel_driver(interface_number)
    except usb.core.USBError as e:
        print(f"Py: Warning: Could not detach kernel driver: {e}.")
    except NotImplementedError:
        print("Py: Warning: Kernel driver detachment not implemented on this platform.")

    try:
        dev.set_configuration()
        print("Py: Device configured by host.")

        cfg = dev.get_active_configuration()
        intf = cfg[(interface_number, 0)]

        ep_in = usb.util.find_descriptor(
            intf,
            custom_match=lambda e: usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN and \
                                   (e.bmAttributes & 0x03) == usb.util.ENDPOINT_TYPE_BULK
        )

        if ep_in is None:
            print("Py: Error: Bulk IN endpoint not found. Check firmware USB descriptors.")
            return

        print(f"Py: Bulk IN EP: Addr 0x{ep_in.bEndpointAddress:02X}, MaxPacketSize {ep_in.wMaxPacketSize} bytes")

        print("\nPy: Ready. Press STM32 button to start recording.")

        all_audio_data = bytearray()
        bytes_received_total = 0
        first_chunk_timeout_ms = 30000

        print(f"Py: Waiting for first data chunk (timeout: {first_chunk_timeout_ms / 1000}s)...")
        try:
            data_chunk = ep_in.read(FIRMWARE_CHUNK_BYTES, timeout=first_chunk_timeout_ms)  
            all_audio_data.extend(data_chunk)
            bytes_received_total += len(data_chunk)
            print(f"Py: Received first chunk: {len(data_chunk)} bytes.")
        except usb.core.USBTimeoutError:
            print("Py: Timeout waiting for the first chunk.")
            return
        except usb.core.USBError as e:
            print(f"Py: USB Error during first read: {e}")
            return

        subsequent_chunk_timeout_ms = 2000  
        start_receive_time = time.time()
        loop_count = 0

        print(f"Py: Receiving audio stream (chunk timeout: {subsequent_chunk_timeout_ms}ms)...")
        while bytes_received_total < TOTAL_BYTES_EXPECTED:
            try:
               
                bytes_to_read = min(FIRMWARE_CHUNK_BYTES, TOTAL_BYTES_EXPECTED - bytes_received_total)
                if bytes_to_read <= 0: 
                    break

                data_chunk = ep_in.read(bytes_to_read, timeout=subsequent_chunk_timeout_ms)

                if not data_chunk:
                    print(f"\nPy: Received empty chunk after {bytes_received_total} bytes. End of stream?")
                    break

                all_audio_data.extend(data_chunk)
                bytes_received_total += len(data_chunk)
                loop_count += 1

                if loop_count % 50 == 0 or bytes_received_total >= TOTAL_BYTES_EXPECTED:
                    now = time.time()
                    elapsed_stream = now - start_receive_time
                    rate_bps = (bytes_received_total / elapsed_stream) if elapsed_stream > 0 else 0
                    print(
                        f"\rPy: Total: {bytes_received_total}/{TOTAL_BYTES_EXPECTED}B ({(bytes_received_total / TOTAL_BYTES_EXPECTED) * 100 :.1f}%). Rate: {rate_bps / 1024:.1f} KiB/s",
                        end="")

            except usb.core.USBTimeoutError:
                print(f"\nPy: Timeout after {bytes_received_total} bytes. Expected {TOTAL_BYTES_EXPECTED}B.")
                break
            except usb.core.USBError as e:
                print(f"\nPy: USB Error during stream: {e}")
                break

        end_receive_time = time.time()
        total_receive_duration = end_receive_time - start_receive_time if bytes_received_total > FIRMWARE_CHUNK_BYTES else 0

        print(f"\n\nPy: Finished receiving. Total bytes: {bytes_received_total}")
        if total_receive_duration > 0:
            avg_rate_bps = (
                                       bytes_received_total - FIRMWARE_CHUNK_BYTES) / total_receive_duration  # Exclude first chunk from rate calc as it had long timeout
            print(f"Py: Stream duration: {total_receive_duration:.2f}s. Avg Rate: {avg_rate_bps / 1024:.2f} KiB/s")

        if not all_audio_data:
            print("Py: No audio data captured.")
            return

        audio_samples = np.frombuffer(all_audio_data, dtype=np.int16)
        num_samples_received = len(audio_samples)
        print(f"Py: Converted to {num_samples_received} i16 samples.")

        actual_duration_secs = num_samples_received / FIRMWARE_SAMPLE_RATE_HZ if FIRMWARE_SAMPLE_RATE_HZ > 0 else 0
        print(
            f"Py: Actual duration from samples: {actual_duration_secs:.2f}s (Expected {FIRMWARE_RECORD_DURATION_SECS}s).")

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # --- Save to WAV file ---
        if num_samples_received > 0:
            wav_filename = f"audio_record_{timestamp}.wav"
            try:
                with wave.open(wav_filename, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(int(FIRMWARE_SAMPLE_RATE_HZ))
                    wf.writeframes(audio_samples.tobytes())
                print(f"Py: Audio saved to {wav_filename}")
            except Exception as e:
                print(f"Py: Error saving WAV: {e}")

        # --- Plot waveform ---
        if num_samples_received > 0:
            png_filename = f"audio_record_{timestamp}.png"
            try:
                time_axis = np.linspace(0, actual_duration_secs, num=num_samples_received, endpoint=False)
                plt.figure(figsize=(15, 6))
                plt.plot(time_axis, audio_samples)
                plt.title(
                    f"Audio Waveform ({timestamp})\n{num_samples_received} samples, {actual_duration_secs:.2f}s @ {FIRMWARE_SAMPLE_RATE_HZ:.0f}Hz")
                plt.xlabel("Time (s)");
                plt.ylabel("Amplitude (i16)");
                plt.grid(True);
                plt.tight_layout()
                plt.savefig(png_filename)
                print(f"Py: Plot saved to {png_filename}")
            except Exception as e:
                print(f"Py: Error plotting: {e}")

    except usb.core.USBError as e:
        print(f"Py: Unhandled USB Error: {e}")
        if "access denied" in str(e).lower(): print("Hint: Run with sudo (Linux/macOS) or check udev rules.")
    except Exception as e:
        print(f"Py: Unexpected error: {e}")
    finally:
        if dev:
            if ep_in:  
                try:
                    pass  
                except Exception as e_ep:
                    print(f"Py: Note: could not perform operations on endpoint before release: {e_ep}")

            usb.util.release_interface(dev, interface_number)  
            print("Py: USB interface released.")
            usb.util.dispose_resources(dev)  
            print("Py: USB resources disposed.")
        else:
            print("Py: No device to release/dispose.")

    print("--- Script finished ---")


if __name__ == "__main__":
    main()