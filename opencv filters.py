import cv2
import numpy as np

# Load image
img = cv2.imread("F1.jpg")

# 1. Gaussian Blur
gauss = cv2.GaussianBlur(img, (7, 7), 0)

# 2. Median Blur
median = cv2.medianBlur(img, 7)

# 3. Sharpen Filter
sharpen_kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
sharpen = cv2.filter2D(img, -1, sharpen_kernel)

# 4. Sobel 
sobel_x = cv2.Sobel(img, -1, 1, 0)   # horizontal edges
sobel_y = cv2.Sobel(img, -1, 0, 1)   # vertical edges

# Show results
cv2.imshow("Original", img)
cv2.imshow("Gaussian Blur", gauss)
cv2.imshow("Median Blur", median)
cv2.imshow("Sharpen", sharpen)
cv2.imshow("Sobel X", sobel_x)
cv2.imshow("Sobel Y", sobel_y)

cv2.waitKey(0)
cv2.destroyAllWindows()
