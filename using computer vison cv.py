import cv2
import numpy as np

# Load Image
img = cv2.imread("F1.jpg")

# Convert to Gray
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#  Resize
resized = cv2.resize(img, (400, 400))

#  Blur 
blur = cv2.GaussianBlur(gray, (5, 5), 0)






# 11. Show results
cv2.imshow("Original", img)
cv2.imshow("Gray", gray)

cv2.waitKey(0)
cv2.destroyAllWindows()
