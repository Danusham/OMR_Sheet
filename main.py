import cv2
import numpy as np

# ---------------------------
# DETECTION CODE (Your logic)
# ---------------------------

# Load image
image = cv2.imread("two.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Preprocessing
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

bubble_contours = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if 500 < area < 2000:  # adjust size filter if needed
        bubble_contours.append(cv2.boundingRect(cnt))

# Sort by Y first, then X
bubble_contours = sorted(bubble_contours, key=lambda b: (b[1], b[0]))

# Separate into left and right columns
mid_x = image.shape[1] // 2
left_col = [b for b in bubble_contours if b[0] < mid_x]
right_col = [b for b in bubble_contours if b[0] >= mid_x]

# Sort each column
left_col = sorted(left_col, key=lambda b: (b[1], b[0]))
right_col = sorted(right_col, key=lambda b: (b[1], b[0]))

choices = ["A", "B", "C", "D"]
results = {}


def detect_answers(column_bubbles, start_q):
    q_num = start_q
    for i in range(0, len(column_bubbles), 4):  # 4 bubbles per question
        row = sorted(column_bubbles[i:i + 4], key=lambda b: b[0])
        marked_choice = None
        for idx, (x, y, w, h) in enumerate(row):
            roi = thresh[y:y + h, x:x + w]
            filled_ratio = cv2.countNonZero(roi) / (w * h)
            if filled_ratio > 0.5:
                marked_choice = choices[idx]
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        results[q_num] = marked_choice
        q_num += 1


# Process both columns
detect_answers(left_col, 1)
detect_answers(right_col, 21)


# ---------------------------
# EVALUATION FUNCTION
# ---------------------------

def evaluate_answers(detected_results, correct_answers):
    total_questions = len(correct_answers)
    correct_count = 0
    for q in range(1, total_questions + 1):
        detected = detected_results.get(q, None)
        correct = correct_answers[q - 1]
        if detected == correct:
            correct_count += 1
            print(f"Q{q}: ✅ Correct ({detected})")
        else:
            print(f"Q{q}: ❌ Wrong (Detected: {detected}, Correct: {correct})")
    print(f"\nTotal Correct: {correct_count} / {total_questions}")
    print(f"Score Percentage: {(correct_count / total_questions) * 100:.2f}%")


# Your correct answer key
correct_answers = [
    "A", "A", "C", "D", "B", "D", "C", "A", "B", "C",
    "A", "A", "C", "D", "B", "D", "C", "A", "B", "C",
    "C", "A", "B", "C", "A", "B", "C", "C", "A", "B",
    "D", "B", "D", "C", "A", "D", "D", "B", "D", "C"
]

# Run evaluation
evaluate_answers(results, correct_answers)

# ---------------------------
# Show detection result
# ---------------------------
cv2.imshow("Detected Answers", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
