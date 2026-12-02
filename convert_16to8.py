#!/usr/bin/env python3
"""
Convert 16-bit PNG images to 8-bit PNG for COLMAP compatibility.

Usage:
    python convert_16to8.py --input png --output images
"""

import cv2
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description='Convert 16-bit PNG to 8-bit PNG')
    parser.add_argument('--input', '-i', default='png', help='Input folder with 16-bit PNGs')
    parser.add_argument('--output', '-o', default='images', help='Output folder for 8-bit PNGs')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    files = [f for f in os.listdir(args.input) if f.endswith('.png') and not f.startswith('.')]
    print(f"Found {len(files)} PNG files in {args.input}/")

    for fname in files:
        input_path = os.path.join(args.input, fname)
        output_path = os.path.join(args.output, fname)

        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Failed to read: {fname}")
            continue

        # 16-bit [0-65535] -> 8-bit [0-255]
        if img.dtype == 'uint16':
            img_8bit = (img / 256).astype('uint8')
        else:
            img_8bit = img  # Already 8-bit

        cv2.imwrite(output_path, img_8bit)
        print(f"Converted: {fname}")

    # Verify
    sample = cv2.imread(os.path.join(args.output, files[0]), cv2.IMREAD_UNCHANGED)
    print(f"\nVerify: dtype={sample.dtype}, shape={sample.shape}")
    print("Done!")

if __name__ == '__main__':
    main()
