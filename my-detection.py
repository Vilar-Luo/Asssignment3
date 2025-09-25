#!/usr/bin/env python3

import jetson_inference
import jetson_utils
import argparse
import os
import sys

# Set up a command-line argument parser to easily specify the input image
parser = argparse.ArgumentParser(description="Object Detection on an image")
parser.add_argument("filename", type=str, help="Path to the input image file")
args = parser.parse_args()

# Check if the file exists
if not os.path.isfile(args.filename):
    print(f"Error: File '{args.filename}' does not exist!")
    exit(1)

print(f"Processing image: {args.filename}")

# Load the pre-trained SSD-Mobilenet-v2 model
try:
    net = jetson_inference.detectNet("ssd-mobilenet-v2", threshold=0.3)  # Lowered threshold
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Load the input image from the file
try:
    img = jetson_utils.loadImage(args.filename)
    print("Image loaded successfully")
except Exception as e:
    print(f"Error loading image: {e}")
    exit(1)

# Perform the object detection on the loaded image
try:
    detections = net.Detect(img)
    print(f"Detection completed. Found {len(detections)} objects")
except Exception as e:
    print(f"Error during detection: {e}")
    exit(1)

# Print a header for the results
print(f"\n=== DETECTION RESULTS FOR: {os.path.basename(args.filename)} ===")
print(f"Number of objects detected: {len(detections)}\n")

# Check if any detections were found
if len(detections) == 0:
    print("No objects detected in the image.")
    print("This could be because:")
    print("1. The image doesn't contain recognizable objects")
    print("2. The confidence threshold is too high")
    print("3. The model isn't trained to recognize objects in this image")
else:
    # Loop through each detected object and print its details
    for i, detection in enumerate(detections):
        try:
            class_name = net.GetClassDesc(detection.ClassID)
            print(f"Object {i+1}: {class_name}")
            print(f"ClassID: {detection.ClassID}")
            print(f"Confidence: {detection.Confidence:.6f}")
            print(f"Left: {detection.Left:.5f}")
            print(f"Top: {detection.Top:.3f}")
            print(f"Right: {detection.Right:.0f}")
            print(f"Bottom: {detection.Bottom:.3f}")
            print(f"Width: {detection.Width:.3f}")
            print(f"Height: {detection.Height:.3f}")
            print(f"Area: {detection.Area:.0f}")
            print(f"Center: ({detection.Center[0]:.3f}, {detection.Center[1]:.3f})")
            print()
        except Exception as e:
            print(f"Error processing detection {i+1}: {e}")

# Save the annotated image
try:
    output_filename = "detected_" + os.path.basename(args.filename)
    jetson_utils.saveImage(output_filename, img)
    print(f"Annotated image saved as: {output_filename}")
except Exception as e:
    print(f"Error saving image: {e}")