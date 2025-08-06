import cv2
import numpy as np
import matplotlib.pyplot as plt

def region_growing(img, seed, threshold=10):
    h, w = img.shape
    visited = np.zeros_like(img, dtype=bool)
    region = np.zeros_like(img, dtype=np.uint8)
    seed_val = int(img[seed[1], seed[0]])  # ensure int

    to_visit = [seed]

    while to_visit:
        x, y = to_visit.pop()
        if visited[y, x]:
            continue
        visited[y, x] = True
        intensity = int(img[y, x])  # ensure int
        if abs(intensity - seed_val) < threshold:
            region[y, x] = 255
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h and not visited[ny, nx]:
                        to_visit.append((nx, ny))
    return region

# Load image safely
img = cv2.imread(r'E:/5th/cv/grayscale_image.jpeg', 0)
if img is None:
    raise FileNotFoundError("Image not found. Check the file path.")

# Check seed validity
seed_point = (100, 100)
h, w = img.shape
if seed_point[0] >= w or seed_point[1] >= h:
    raise ValueError("Seed point is outside image dimensions.")

# Run region growing
segmented = region_growing(img, seed_point, threshold=15)

# Display results
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')
plt.subplot(1, 2, 2)
plt.title("Region Grown Segmentation")
plt.imshow(segmented, cmap='gray')
plt.show()
