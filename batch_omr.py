import cv2
import numpy as np
import os
import csv


# ---------------------------
# DETECTION FUNCTION
# ---------------------------
def detect_answers_from_image(image_path):
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubble_contours = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 500 < area < 2000:  # adjust if needed
            bubble_contours.append(cv2.boundingRect(cnt))

    bubble_contours = sorted(bubble_contours, key=lambda b: (b[1], b[0]))
    mid_x = image.shape[1] // 2
    left_col = sorted([b for b in bubble_contours if b[0] < mid_x], key=lambda b: (b[1], b[0]))
    right_col = sorted([b for b in bubble_contours if b[0] >= mid_x], key=lambda b: (b[1], b[0]))

    choices = ["A", "B", "C", "D"]
    results = {}

    def detect_column_answers(column_bubbles, start_q):
        q_num = start_q
        for i in range(0, len(column_bubbles), 4):
            row = sorted(column_bubbles[i:i + 4], key=lambda b: b[0])
            marked_choice = None
            for idx, (x, y, w, h) in enumerate(row):
                roi = thresh[y:y + h, x:x + w]
                filled_ratio = cv2.countNonZero(roi) / (w * h)
                if filled_ratio > 0.5:
                    marked_choice = choices[idx]
            results[q_num] = marked_choice
            q_num += 1

    detect_column_answers(left_col, 1)
    detect_column_answers(right_col, 21)

    return results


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
    percentage = (correct_count / total_questions) * 100
    return correct_count, percentage


# ---------------------------
# MAIN: PROCESS MULTIPLE FILES
# ---------------------------
folder_path = "omr_sheets"  # folder containing all 50 OMR sheet images
output_csv = "omr_results.csv"

# Your correct answer key
correct_answers = [
    "A", "A", "C", "D", "B", "D", "C", "A", "B", "C",
    "A", "A", "C", "D", "B", "D", "C", "A", "B", "C",
    "C", "A", "B", "C", "A", "B", "C", "C", "A", "B",
    "D", "B", "D", "C", "A", "D", "D", "B", "D", "C"
]

# Open CSV file for writing
with open(output_csv, mode='w', newline='') as file:
    writer = csv.writer(file)
    # Header row
    writer.writerow(["File Name", "Total Correct", "Percentage"])

    # Process each image in the folder
    for filename in os.listdir(folder_path):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            file_path = os.path.join(folder_path, filename)
            detected = detect_answers_from_image(file_path)
            correct_count, percentage = evaluate_answers(detected, correct_answers)
            writer.writerow([filename, correct_count, f"{percentage:.2f}"])
            print(f"Processed {filename}: {correct_count} correct ({percentage:.2f}%)")

print(f"\n✅ All results saved to {output_csv}")
