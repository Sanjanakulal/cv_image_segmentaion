
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Adjustable thresholds
VAR_THRESHOLD = 300
MEAN_DIFF_THRESHOLD = 30  # Allowable difference in mean intensity to merge

# Split based on variance
def split(image, x, y, w, h):
    region = image[y:y+h, x:x+w]
    mean, stddev = cv2.meanStdDev(region)
    variance = stddev[0]**2
    if w <= 8 or h <= 8 or variance < VAR_THRESHOLD:
        return [(x, y, w, h)]
    half_w, half_h = w // 2, h // 2
    regions = []
    regions += split(image, x, y, half_w, half_h)
    regions += split(image, x + half_w, y, w - half_w, half_h)
    regions += split(image, x, y + half_h, half_w, h - half_h)
    regions += split(image, x + half_w, y + half_h, w - half_w, h - half_h)
    return regions

# Merge adjacent similar regions
def merge(image, regions):
    merged = []
    visited = [False] * len(regions)

    for i in range(len(regions)):
        if visited[i]:
            continue
        x1, y1, w1, h1 = regions[i]
        region1 = image[y1:y1+h1, x1:x1+w1]
        mean1, _ = cv2.meanStdDev(region1)
        merged_rect = [x1, y1, x1 + w1, y1 + h1]  # x1, y1, x2, y2

        for j in range(i+1, len(regions)):
            if visited[j]:
                continue
            x2, y2, w2, h2 = regions[j]
            region2 = image[y2:y2+h2, x2:x2+w2]
            mean2, _ = cv2.meanStdDev(region2)

            # Check mean similarity and loose spatial proximity
            if abs(mean1[0][0] - mean2[0][0]) < MEAN_DIFF_THRESHOLD:
                if abs(x1 - x2) <= 8 and abs(y1 - y2) <= 8:
                    # Merge bounding boxes
                    min_x = min(merged_rect[0], x2)
                    min_y = min(merged_rect[1], y2)
                    max_x = max(merged_rect[2], x2 + w2)
                    max_y = max(merged_rect[3], y2 + h2)
                    merged_rect = [min_x, min_y, max_x, max_y]
                    visited[j] = True

        merged.append((merged_rect[0], merged_rect[1],
                       merged_rect[2] - merged_rect[0],
                       merged_rect[3] - merged_rect[1]))
        visited[i] = True

    return merged

# Draw rectangles on segmented regions
def draw_segments(image, regions):
    out_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in regions:
        cv2.rectangle(out_img, (x, y), (x+w, y+h), (0, 255, 0), 1)
    return out_img



# Load your grayscale image
img = cv2.imread(r'E:\5th\cv\grayscale_image.jpeg', cv2.IMREAD_GRAYSCALE)
if img is None:
    raise FileNotFoundError("Image not found. Check the file path.")

height, width = img.shape

# Perform split and merge
split_regions = split(img, 0, 0, width, height)
merged_regions = merge(img, split_regions)

# Draw segmented results
split_result_img = draw_segments(img, split_regions)
merged_result_img = draw_segments(img, merged_regions)

# Show results side-by-side
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(img, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title(f"Split Segmentation\n{len(split_regions)} regions")
plt.imshow(split_result_img)
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title(f"Merged Segmentation\n{len(merged_regions)} regions")
plt.imshow(merged_result_img)
plt.axis('off')

plt.tight_layout()
plt.show()

 