# Computer Vision practicals: team guide for the AR Word Search project

All code assumes `import cv2 as cv` and `import numpy as np`. Paths are inside `src/ar_wordsearch/`.

## Pipeline map

| Stage | What it does | Topics to read |
|---|---|---|
| Input | Camera, video, folder | 1 |
| Preprocess | Clean and binarize the frame | 3, 4, 5, 6, 9 |
| Grid | Find the puzzle and flatten it | 2, 10 |
| Reader | Recognize each letter | 7, 11, 13 |
| Solver | Search the words | plain Python, no OpenCV |
| Tracker | Follow the grid between frames | 12 |
| Render | Draw the answers back on the frame | 2, 14 |

## 1. Image basics

An image is a NumPy array indexed `[row, col]` (y, x). Color order is **BGR**. OpenCV sizes are **(width, height)**, the reverse of `shape`.

```python
img = cv.imread(path, cv.IMREAD_GRAYSCALE)      # None if it fails, no exception
gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
small = cv.resize(img, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
rot = cv.rotate(img, cv.ROTATE_90_CLOCKWISE)
```

| Interpolation | Pixels used | Use for |
|---|---|---|
| `INTER_NEAREST` | 1 | masks and labels (creates no new values) |
| `INTER_LINEAR` | 2×2 | general warping |
| `INTER_CUBIC` | 4×4 | sharper enlarging, slower |
| `INTER_AREA` | area average | shrinking (avoids aliasing) |

**In the project:** `input_source/` (reading, width limit), `utils/glyph.py` (letter resize), `utils/perspective.py` (grid rotations).

## 2. Geometric transformations

**Affine** (2×3 matrix, 3 point pairs) covers translation, rotation, scale and shear. Parallel lines stay parallel.
**Perspective / homography** (3×3 matrix, 4 point pairs) models a tilted camera. Lines stay straight, parallel lines may converge.

```python
M = cv.getAffineTransform(src3, dst3)
out = cv.warpAffine(img, M, (w, h))

H = cv.getPerspectiveTransform(src4, dst4)      # float32 arrays, same corner order in both
flat = cv.warpPerspective(img, H, (side, side))
back = cv.warpPerspective(overlay, np.linalg.inv(H), (w, h))
pts = cv.perspectiveTransform(points.reshape(-1, 1, 2), H)   # moves points, not pixels
```

`borderMode` sets what fills pixels that come from outside the source (`BORDER_CONSTANT`, `BORDER_REPLICATE`).

**In the project:** the core of the AR effect. `utils/perspective.py` flattens the grid, `ar_rendering/renderer.py` warps the drawing back.

## 3. Histograms and equalization

A histogram counts pixels per intensity. Equalization spreads them to raise contrast. **CLAHE** does it per tile and limits amplification, so uneven light is handled without blowing up noise.

```python
hist = cv.calcHist([gray], [0], None, [256], [0, 256])   # images, channel, mask, bins, range
eq = cv.equalizeHist(gray)
clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))   # project tool, built on the lecture idea
out = clahe.apply(gray)
```

A higher `clipLimit` gives more contrast and more noise.

**In the project:** `utils/illumination.py` (`clahe_clip`).

## 4. Smoothing filters

| Filter | Best for | Effect on edges |
|---|---|---|
| Average `cv.blur` | simple smoothing | blurs them |
| Gaussian | sensor noise | blurs less than average |
| Median | salt and pepper noise | keeps them |

```python
cv.blur(img, (k, k))
cv.GaussianBlur(img, (k, k), sigmaX=0)   # 0 = sigma computed from k
cv.medianBlur(img, k)                    # k odd, > 1
```

**In the project:** `utils/filters.py` (`denoise`, `denoise_ksize`). A large kernel erases thin letter strokes.

## 5. Edge detection

An edge is a strong intensity change. **Sobel** measures the first derivative in one direction. **Canny** smooths, takes gradients, thins edges, then applies two thresholds.

```python
gx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=3)   # dx=1: vertical edges
gy = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=3)   # dy=1: horizontal edges
gx = cv.convertScaleAbs(gx)
edges = cv.Canny(gray, 80, 160)
```

`CV_64F` keeps negative slopes, which `uint8` would cut to 0. In Canny, pixels above the high threshold are edges; those between the two survive only if connected to a strong one.

**In the project:** an alternative for grid finding. `utils/quality.py` uses a related derivative (Laplacian) to reject blurry frames.

## 6. Thresholding

| Method | Threshold | Use when |
|---|---|---|
| Global | one value you choose | lighting is even |
| Otsu | one value chosen from the histogram | two clear brightness groups |
| Adaptive | a value per neighborhood | shadows or uneven light |

```python
_, b = cv.threshold(gray, 127, 255, cv.THRESH_BINARY)
t, b = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
b = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                         cv.THRESH_BINARY_INV, 31, 10)   # blockSize, C
```

- `blockSize` (odd, ≥ 3): neighborhood size. It should be larger than a letter stroke.
- `C`: subtracted from the local mean. Raise it to remove paper noise.
- `_INV`: makes dark ink white, which morphology and contours expect.
- Otsu benefits from a Gaussian blur first.

**In the project:** `utils/threshold.py` (`threshold`, `block_size`, `threshold_c`), Otsu in `utils/glyph.py` and `grid_processing/detection.py`.

## 7. Morphology and skeleton

These operate on binary shapes with a small **structuring element**.

| Operation | Effect |
|---|---|
| Erode | shrinks white areas |
| Dilate | grows white areas |
| Open (erode, dilate) | removes small noise |
| Close (dilate, erode) | fills small gaps |
| Gradient (dilate − erode) | outline |

```python
k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))   # also MORPH_RECT, MORPH_CROSS
clean = cv.morphologyEx(binary, cv.MORPH_OPEN, k)
thick = cv.dilate(binary, k, iterations=2)
```

**Skeleton** reduces a shape to 1-pixel lines while keeping its structure:

```python
def skeleton(binary):
    k = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
    out = np.zeros_like(binary)
    while cv.countNonZero(binary):
        eroded = cv.erode(binary, k)
        out = cv.bitwise_or(out, cv.subtract(binary, cv.dilate(eroded, k)))
        binary = eroded
    return out
```

**In the project:** closing grid lines (`grid_processing/detection.py`), background estimation (`utils/illumination.py`), cleaning the hand mask (`utils/occlusion.py`), `utils/skeleton.py`.

## 8. Frequency domain filtering

The Fourier transform splits an image into slow changes (low frequencies: lighting, smooth areas) and fast ones (high: edges, noise). Low-pass blurs, high-pass keeps detail.

```python
F = np.fft.fftshift(np.fft.fft2(gray))          # low frequencies moved to the center
h, w = gray.shape
mask = np.zeros((h, w), np.uint8)
cv.circle(mask, (w // 2, h // 2), 30, 1, -1)    # radius = cutoff; 1 - mask gives high-pass
result = np.abs(np.fft.ifft2(np.fft.ifftshift(F * mask)))
```

A sharp circular mask causes ringing; a Gaussian mask avoids it.

**In the project:** not used. It explains why subtracting or dividing by a blurred background removes shadows.

## 9. Image pyramids

The same image at several resolutions.

```python
half = cv.pyrDown(img)     # blur, then drop every other row and column
big = cv.pyrUp(half)       # doubles the size; lost detail does not return
```

**In the project:** `utils/pyramid.py` (`pyramid_levels`) for faster detection. Scale the found corners back to full size.

## 10. Contours and Hough

**Edges** are loose pixels. **Contours** are ordered boundary points of shapes in a binary image.

```python
cnts, hierarchy = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
cv.drawContours(img, cnts, -1, (0, 255, 0), 2)       # -1 = all
area = cv.contourArea(c)
quad = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)   # project tool
is_grid = len(quad) == 4 and cv.isContourConvex(quad)
```

- Mode: `RETR_EXTERNAL` outer only, `RETR_LIST` all without nesting, `RETR_TREE` / `RETR_CCOMP` with nesting (holes).
- `CHAIN_APPROX_SIMPLE` stores only the ends of straight segments.

**Hough transform:** each edge pixel votes for the shapes it could belong to; peaks are detections.

```python
circles = cv.HoughCircles(cv.medianBlur(gray, 5), cv.HOUGH_GRADIENT, dp=1, minDist=40,
                          param1=100, param2=30, minRadius=10, maxRadius=80)
```

`minDist`: between centers. `param1`: Canny high threshold. `param2`: votes needed (lower finds more, including false ones). The result can be `None`.

**In the project:** contours find the puzzle's outer square (`grid_processing/detection.py`) and count letter holes for O, Q, B (`utils/glyph.py`). Hough is not used.

## 11. Inpainting

Fills masked pixels from their surroundings.

```python
out = cv.inpaint(img, mask, 3, cv.INPAINT_TELEA)   # mask: non-zero = fill; 3 = radius
```

**In the project:** not used. It could remove pen marks on a printed grid before reading.

## 12. Features and matching

A **keypoint** is a place that is easy to find again. A **descriptor** is the numbers describing its surroundings.

| Method | Notes | Match with |
|---|---|---|
| Harris | corners only; rotation invariant, not scale | none (no descriptor) |
| FAST | very fast corner detector | none |
| SIFT | scale and rotation invariant, slower | `NORM_L2` |
| ORB | fast binary alternative | `NORM_HAMMING` |

```python
corners = cv.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)

orb = cv.ORB_create(nfeatures=500)
kp1, d1 = orb.detectAndCompute(ref, None)
kp2, d2 = orb.detectAndCompute(frame, None)
pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(d1, d2, k=2)
good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]

if len(good) >= 4:
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv.findHomography(src, dst, cv.RANSAC, 3.0)
```

- `nfeatures`, `fastThreshold` (lower finds more), `scaleFactor`, `nlevels` control ORB.
- **Ratio test** (0.75): keeps a match only if clearly better than the second best.
- **RANSAC** threshold (3.0 px): maximum error for a point to count as correct.
- Repeated patterns, such as grid lines and letters, cause false matches.

**In the project:** `tracking/trackers.py`. The ORB tracker uses this flow (`n_features`, `match_ratio`). The LK tracker follows points with optical flow (`goodFeaturesToTrack`, `calcOpticalFlowPyrLK`, not covered in the lectures) and then uses the same RANSAC homography.

## 13. HOG and template matching

**HOG** describes shape by histograms of gradient directions in small cells. It has a fixed size and is not rotation invariant.

```python
hog = cv.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)  # window, block, stride, cell, bins
vec = hog.compute(letter32)
```

OpenCV 5 removed `HOGDescriptor`.

**Template matching** slides a small image over a bigger one and scores each position. It handles no rotation or scale change.

```python
res = cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED)
_, score, _, top_left = cv.minMaxLoc(res)      # 1.0 = perfect
```

**In the project:** the natural way to read letters (`letter_reader/`, templates in `assets/`). Flatten and normalize each cell first. HOG is an option if look-alike letters are confused.

## 14. Masks, bitwise operations and blending

A mask is white where pixels should be used.

```python
fg = cv.bitwise_and(img, img, mask=mask)
bg = cv.bitwise_and(frame, frame, mask=cv.bitwise_not(mask))
out = cv.add(bg, fg)                                # saturates at 255
mix = cv.addWeighted(frame, 1.0, overlay, 0.5, 0)   # src1, alpha, src2, beta, gamma
```

**In the project:** `ar_rendering/renderer.py` (`alpha`, drawing the highlights).

## 15. Segmentation with K-means

Groups pixels into K color clusters.

```python
data = np.float32(img.reshape(-1, 3))
crit = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 10, 1.0)   # stop rule
_, labels, centers = cv.kmeans(data, K, None, crit, 10, cv.KMEANS_RANDOM_CENTERS)  # 10 = attempts
seg = np.uint8(centers)[labels.ravel()].reshape(img.shape)
```

**In the project:** not used; too slow to run on every frame.

## 16. Background subtraction and motion

**Frame differencing** compares two frames. **Background subtractors** learn a model of the static scene.

```python
diff = cv.absdiff(prev_gray, gray)
_, moving = cv.threshold(diff, 25, 255, cv.THRESH_BINARY)

sub = cv.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
fg = sub.apply(frame)          # 255 foreground, 127 shadow
```

- `history`: frames used to learn the background.
- `varThreshold`: higher is less sensitive.
- MOG and GMG are in `cv.bgsegm` and need `opencv-contrib-python`.
- These assume a still camera.

**In the project:** differencing rejects moving frames (`utils/quality.py`, `max_motion`) and finds a hand over the grid by comparing flattened views (`utils/occlusion.py`, `occlusion_threshold`).

## Team rules of thumb

- Debug one stage at a time with **Debug images** turned on in the app.
- Keep every kernel and `blockSize` odd.
- Binary convention: ink is white (255), background black.
- Keep corner order identical everywhere: a wrong order mirrors or twists the warp.
- Compare settings with two pipelines side by side and watch the timing against 15 FPS (66 ms).
