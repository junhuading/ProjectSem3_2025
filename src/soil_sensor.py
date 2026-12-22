#!/usr/bin/env python3
"""Measure soil moisture with an FC-28 sensor on a Raspberry Pi 5.

The FC-28 module is an LM393 comparator board with four pins:
VCC, GND, DO (digital threshold output) and AO (analog output).

Two read modes are supported:

digital  Read DO on a GPIO pin.  The blue trimmer on the module sets the
         wet/dry threshold.  This gives WET or DRY only - not a percentage.
         Recommended wiring:
             FC-28 VCC -> Raspberry Pi 3.3V (physical pin 1)
             FC-28 GND -> Raspberry Pi GND  (physical pin 6)
             FC-28 DO  -> GPIO17            (physical pin 11)
             FC-28 AO  -> leave unconnected

analog   Read AO through an ADS1115 16-bit ADC over I2C.  This gives a
         voltage and an estimated soil-moisture percentage.  Required wiring:
             FC-28 VCC -> 3.3V,  FC-28 GND -> GND
             FC-28 AO  -> ADS1115 A0
             ADS1115 VDD -> 3.3V, GND -> GND
             ADS1115 SDA -> GPIO2 (physical pin 3)
             ADS1115 SCL -> GPIO3 (physical pin 5)
             ADS1115 ADDR -> GND (I2C address 0x48)
         Enable I2C first, then reboot:
             sudo raspi-config nonint do_i2c 0
             sudo reboot
         Calibrate DRY_VOLTAGE (probe in dry air) and WET_VOLTAGE (probe in
         water or saturated soil); the defaults are only ballpark values.

This module is standalone: it does not change the simulated-data pipeline
run by run_all.sh.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

ADS1115_REG_CONVERT = 0x00
ADS1115_REG_CONFIG = 0x01
ADS1115_FSR_VOLTS = 4.096  # PGA = +/-4.096 V (safe for a 3.3 V sensor output)

CSV_FIELDS = [
    "timestamp",
    "mode",
    "gpio",
    "level",
    "voltage_v",
    "moisture_pct",
    "state",
]


def read_ads1115_voltage(bus, address: int, channel: int) -> float:
    """One single-shot conversion of AIN<channel> against GND."""
    if channel not in (0, 1, 2, 3):
        raise ValueError("ADS1115 channel must be 0, 1, 2 or 3")
    mux = 4 + channel           # 100..111 = AIN0..AIN3 single-ended
    pga = 1                     # +/-4.096 V
    data_rate = 4               # 128 samples/s
    config = 0x8000 | (mux << 12) | (pga << 9) | (1 << 8) | (data_rate << 5) | 0x0003
    bus.write_i2c_block_data(
        address,
        ADS1115_REG_CONFIG,
        [(config >> 8) & 0xFF, config & 0xFF],
    )
    time.sleep(0.012)
    raw_bytes = bus.read_i2c_block_data(address, ADS1115_REG_CONVERT, 2)
    raw = (raw_bytes[0] << 8) | raw_bytes[1]
    if raw & 0x8000:
        raw -= 0x10000
    return raw * ADS1115_FSR_VOLTS / 32768.0


def moisture_from_voltage(voltage: float, dry_voltage: float, wet_voltage: float) -> float:
    """Linear calibration for an FC-28: AO voltage falls as moisture rises."""
    if dry_voltage <= wet_voltage:
        raise ValueError("--dry-voltage must be greater than --wet-voltage")
    pct = (dry_voltage - voltage) / (dry_voltage - wet_voltage) * 100.0
    return max(0.0, min(100.0, pct))


def make_reader(args):
    """Return (read_one, close).  Imports hardware libraries lazily."""
    if args.mode == "digital":
        try:
            from gpiozero import DigitalInputDevice
        except ImportError:
            raise SystemExit(
                "gpiozero is not installed. On Raspberry Pi OS run: "
                "sudo apt install -y python3-gpiozero"
            )

        try:
            # Internal pull-up: an unconnected DO wire reads HIGH (DRY) instead
            # of being pulled LOW and falsely reported as WET.
            device = DigitalInputDevice(args.pin, pull_up=True)
        except Exception as exc:  # e.g. pin already in use, bad GPIO number
            raise SystemExit(f"Cannot open GPIO{args.pin}: {exc}")
        time.sleep(0.2)

        def read_one():
            # gpiozero treats a pulled-up input as active-low by default:
            # device.value is 0 for a logic-high pin and 1 for a logic-low pin.
            level = 1 - int(device.value)
            wet = (level == 0) if args.wet_level == "low" else (level == 1)
            return {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mode": "digital",
                "gpio": args.pin,
                "level": level,
                "voltage_v": "",
                "moisture_pct": "",
                "state": "WET" if wet else "DRY",
            }

        return read_one, device.close

    # analog via ADS1115
    i2c_path = Path(f"/dev/i2c-{args.bus}")
    if not i2c_path.exists():
        raise SystemExit(
            f"{i2c_path} does not exist. Enable I2C on the Raspberry Pi first:\n"
            "  sudo raspi-config nonint do_i2c 0\n"
            "  sudo reboot\n"
            "Until an ADS1115 is attached, use: --mode digital --pin 17"
        )
    try:
        from smbus2 import SMBus
    except ImportError:
        raise SystemExit(
            "smbus2 is not installed. On Raspberry Pi OS run: "
            "sudo apt install -y python3-smbus2"
        )
    try:
        bus = SMBus(args.bus)
    except Exception as exc:
        raise SystemExit(f"Cannot open I2C bus {args.bus}: {exc}")

    def read_one():
        voltage = read_ads1115_voltage(bus, args.address, args.channel)
        pct = moisture_from_voltage(voltage, args.dry_voltage, args.wet_voltage)
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": "analog",
            "gpio": "",
            "level": "",
            "voltage_v": f"{voltage:.4f}",
            "moisture_pct": f"{pct:.1f}",
            "state": "WET" if pct >= 50.0 else "DRY",
        }

    return read_one, bus.close


def format_line(row: dict) -> str:
    if row["mode"] == "digital":
        return (
            f"{row['timestamp']}  GPIO{row['gpio']} level={row['level']}  "
            f"state={row['state']}  (digital threshold only, not a percentage)"
        )
    return (
        f"{row['timestamp']}  AO={row['voltage_v']} V  "
        f"moisture={row['moisture_pct']}%  state={row['state']}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Read an FC-28 soil-moisture sensor on a Raspberry Pi 5.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 src/soil_sensor.py --mode digital --pin 17\n"
            "  python3 src/soil_sensor.py --mode analog --dry-voltage 2.8 --wet-voltage 1.2\n"
            "  python3 src/soil_sensor.py --mode analog --interval 60 --count 0 "
            "--csv data/raw/soil_sensor_log.csv\n"
        ),
    )
    parser.add_argument("--mode", choices=["digital", "analog"], default="digital")
    parser.add_argument("--pin", type=int, default=17,
                        help="BCM GPIO number used for DO in digital mode (default 17)")
    parser.add_argument("--wet-level", choices=["low", "high"], default="low",
                        help="DO logic level that means WET (default low)")
    parser.add_argument("--bus", type=int, default=1, help="I2C bus number (default 1)")
    parser.add_argument("--address", type=lambda s: int(s, 0), default=0x48,
                        help="ADS1115 I2C address (default 0x48)")
    parser.add_argument("--channel", type=int, choices=[0, 1, 2, 3], default=0,
                        help="ADS1115 input channel AIN0..AIN3 (default 0)")
    parser.add_argument("--dry-voltage", type=float, default=2.8,
                        help="AO voltage measured in dry air (calibration)")
    parser.add_argument("--wet-voltage", type=float, default=1.2,
                        help="AO voltage measured in water or saturated soil (calibration)")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between readings (default 1.0)")
    parser.add_argument("--count", type=int, default=1,
                        help="number of readings; 0 = continuous until Ctrl+C (default 1)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="append readings to this CSV file (header is created automatically)")
    args = parser.parse_args(argv)

    if args.interval < 0:
        raise SystemExit("--interval must be >= 0")
    if args.count < 0:
        raise SystemExit("--count must be >= 0")

    read_one, close = make_reader(args)
    csv_file = None
    writer = None
    try:
        if args.csv is not None:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            need_header = not args.csv.exists() or args.csv.stat().st_size == 0
            csv_file = args.csv.open("a", newline="", encoding="utf-8")
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            if need_header:
                writer.writeheader()
        n = 0
        while args.count == 0 or n < args.count:
            row = read_one()
            print(format_line(row), flush=True)
            if writer is not None:
                writer.writerow(row)
                csv_file.flush()
            n += 1
            if args.count == 0 or n < args.count:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    finally:
        if csv_file is not None:
            csv_file.close()
        close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
