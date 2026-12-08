## Setup

Install the required Python dependencies (`numpy` and `sounddevice`):

```bash
pip3 install numpy sounddevice
```

## How to Run

1. Set your computer's speaker volume to **~50–60%** in a reasonably quiet room and grant terminal microphone permissions if prompted.
2. Open **two split terminal windows** in the repository directory.

**Terminal 1 — Start the Receiver first:**
```bash
python3 modem.py --mode receiver
```

**Terminal 2 — Start the Sender:**
```bash
python3 modem.py --mode sender
```

3. Type any short message (up to 64 characters, e.g., `CSCI-4345 Acoustic Modem`) into the Sender terminal and press **Enter** to transmit over sound and observe the two-way `DATA` / `ACK` handshake.
