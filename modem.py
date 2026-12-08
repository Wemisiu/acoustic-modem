import argparse
import time
import numpy as np
import sounddevice as sd

# --- Physical Layer (Layer 1) Constants ---
SAMPLE_RATE = 44100
BIT_DURATION = 0.04        # 40 ms per bit (25 bps)
PREAMBLE_DURATION = 0.30   # 300 ms wake-up tone

FREQ_PREAMBLE = 1200
FREQ_0 = 1800
FREQ_1 = 2400

SAMPLES_PER_BIT = int(SAMPLE_RATE * BIT_DURATION)

# --- Data Link & Transport Constants ---
SFD = 0x7E                 # Start Frame Delimiter (01111110)
TYPE_DATA = 0x01
TYPE_ACK = 0x02
TIMEOUT_SEC = 2.5
MAX_RETRIES = 5


# ==========================================
# DATA LINK LAYER: CRC-8 & Framing
# ==========================================
def compute_crc8(data: bytes) -> int:
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def build_frame(frame_type: int, seq: int, payload: bytes = b"") -> str:
    length = len(payload)
    header_and_body = bytes([frame_type, seq, length]) + payload
    crc = compute_crc8(header_and_body)
    full_frame = bytes([SFD]) + header_and_body + bytes([crc])
    return "".join(f"{b:08b}" for b in full_frame)


# ==========================================
# PHYSICAL LAYER: BFSK Modulation & Demod
# ==========================================
def generate_tone(freq: float, duration: float) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    wave = 0.75 * np.sin(2 * np.pi * freq * t)
    fade_len = int(SAMPLE_RATE * 0.004)
    fade = np.linspace(0, 1, fade_len)
    wave[:fade_len] *= fade
    wave[-fade_len:] *= fade[::-1]
    return wave


def transmit_bits(bitstring: str):
    signal = [
        np.zeros(int(SAMPLE_RATE * 0.15)),
        generate_tone(FREQ_PREAMBLE, PREAMBLE_DURATION),
    ]
    for bit in bitstring:
        signal.append(generate_tone(FREQ_1 if bit == "1" else FREQ_0, BIT_DURATION))
    signal.append(np.zeros(int(SAMPLE_RATE * 0.15)))

    audio = np.concatenate(signal).astype(np.float32)
    sd.play(audio, SAMPLE_RATE)
    sd.wait()  # Half-duplex block: prevents self-echo capture


def get_freq_energy(samples: np.ndarray, target_freq: float) -> float:
    windowed = samples * np.hanning(len(samples))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / SAMPLE_RATE)
    band = (freqs >= target_freq - 65) & (freqs <= target_freq + 65)
    return float(np.max(spectrum[band])) if np.any(band) else 0.0


def read_byte(stream) -> int | None:
    bits = ""
    for _ in range(8):
        audio, _ = stream.read(SAMPLES_PER_BIT)
        samples = audio.flatten()
        e0 = get_freq_energy(samples, FREQ_0)
        e1 = get_freq_energy(samples, FREQ_1)
        if max(e0, e1) < 1.2:
            return None
        bits += "1" if e1 > e0 else "0"
    return int(bits, 2)


def listen_for_frame(timeout: float | None = None):
    """Listens for one complete Data Link frame. Returns (type, seq, payload) or None."""
    chunk_size = int(SAMPLE_RATE * 0.04)
    start_time = time.time()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while True:
            if timeout is not None and (time.time() - start_time) > timeout:
                return None

            audio, _ = stream.read(chunk_size)
            samples = audio.flatten()

            e_pre = get_freq_energy(samples, FREQ_PREAMBLE)
            e0 = get_freq_energy(samples, FREQ_0)
            e1 = get_freq_energy(samples, FREQ_1)

            # Detect 1200 Hz wake-up preamble
            if e_pre > 4.5 and e_pre > (e0 * 2.0) and e_pre > (e1 * 2.0):
                # Skip remainder of 300 ms preamble
                rem_samples = int(SAMPLE_RATE * (PREAMBLE_DURATION - 0.04))
                stream.read(rem_samples)

                sfd = read_byte(stream)
                if sfd != SFD:
                    print(f"[LINK] Invalid SFD ({sfd}), dropping noise trigger.")
                    continue

                f_type = read_byte(stream)
                seq = read_byte(stream)
                length = read_byte(stream)
                if None in (f_type, seq, length) or length > 64:
                    print("[LINK] Truncated header, dropping frame.")
                    continue

                payload_bytes = bytearray()
                corrupted = False
                for _ in range(length):
                    b = read_byte(stream)
                    if b is None:
                        corrupted = True
                        break
                    payload_bytes.append(b)

                recv_crc = read_byte(stream)
                if corrupted or recv_crc is None:
                    print("[LINK] Signal lost mid-frame.")
                    continue

                calc_crc = compute_crc8(bytes([f_type, seq, length]) + bytes(payload_bytes))
                if calc_crc != recv_crc:
                    print(f"[LINK] CRC-8 MISMATCH (expected 0x{calc_crc:02X}, got 0x{recv_crc:02X}) -> Frame Dropped!")
                    continue

                return (f_type, seq, bytes(payload_bytes))


# ==========================================
# TRANSPORT LAYER: Stop-and-Wait ARQ
# ==========================================
def run_sender():
    seq = 0
    print("=== Acoustic Modem SENDER (Stop-and-Wait ARQ) ===")
    while True:
        msg = input("\nEnter message to transmit (or 'q' to quit): ").strip()
        if msg.lower() == "q":
            break
        if not msg:
            continue

        payload = msg.encode("utf-8")
        frame_bits = build_frame(TYPE_DATA, seq, payload)

        for attempt in range(1, MAX_RETRIES + 1):
            print(f"[RDT] Sending DATA Frame (Seq={seq}, Attempt={attempt}/{MAX_RETRIES})...")
            transmit_bits(frame_bits)

            print(f"[RDT] Waiting up to {TIMEOUT_SEC}s for ACK {seq}...")
            reply = listen_for_frame(timeout=TIMEOUT_SEC)

            if reply is not None:
                r_type, r_seq, _ = reply
                if r_type == TYPE_ACK and r_seq == seq:
                    print(f"[RDT] ACK {seq} received! Delivery confirmed.")
                    seq = 1 - seq  # Flip sequence bit (0 <-> 1)
                    break
                else:
                    print(f"[RDT] Unexpected frame (Type={r_type}, Seq={r_seq}), ignoring.")
            else:
                print(f"[RDT] TIMEOUT waiting for ACK {seq} -> Retransmitting...")
        else:
            print("[RDT] Failed to deliver after max retries.")


def run_receiver():
    expected_seq = 0
    print("=== Acoustic Modem RECEIVER (Stop-and-Wait ARQ) ===")
    print("Listening for incoming frames... (Ctrl+C to stop)\n")
    try:
        while True:
            frame = listen_for_frame(timeout=None)
            if frame is None:
                continue

            f_type, seq, payload = frame
            if f_type == TYPE_DATA:
                if seq == expected_seq:
                    text = payload.decode("utf-8", errors="replace")
                    print(f"[DELIVERED] Seq={seq} | Payload: \"{text}\"")
                    expected_seq = 1 - expected_seq
                else:
                    print(f"[RDT] Duplicate Frame (Seq={seq}) detected -> Re-sending ACK {seq}")

                # Brief pause so sender switches from speaker to mic before ACK plays
                time.sleep(0.25)
                print(f"[RDT] Transmitting ACK {seq}...")
                ack_bits = build_frame(TYPE_ACK, seq)
                transmit_bits(ack_bits)
    except KeyboardInterrupt:
        print("\nReceiver stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BFSK Acoustic Modem with RDT 3.0")
    parser.add_argument("--mode", choices=["sender", "receiver"], required=True)
    args = parser.parse_args()

    if args.mode == "sender":
        run_sender()
    else:
        run_receiver()
        