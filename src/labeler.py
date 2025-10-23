import cv2
import os
import csv

def label_images(image_dir, output_csv):
    images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png'))]
    images.sort()

    # Load existing labels if CSV exists
    labeled = {}
    if os.path.exists(output_csv):
        with open(output_csv, newline='') as csvfile:
            reader = csv.reader(csvfile)
            labeled = {rows[0]: rows[1] for rows in reader}

    with open(output_csv, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)

        for img_name in images:
            if img_name in labeled:
                print(f"Skipping {img_name}, already labeled as {labeled[img_name]}")
                continue

            img_path = os.path.join(image_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Failed to load {img_path}")
                continue

            cv2.imshow('Labeling - Press d: Defect, n: No Defect, q: Quit', img)
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord('d'):
                    label = 1
                    break
                elif key == ord('n'):
                    label = 0
                    break
                elif key == ord('q'):
                    print("Exiting labeling.")
                    cv2.destroyAllWindows()
                    return

            writer.writerow([img_name, label])
            print(f"Labeled {img_name} as {'Defect' if label == 1 else 'No Defect'}")

    cv2.destroyAllWindows()
    print(f"Labeling complete. Labels saved to {output_csv}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Label images as defect or no defect.')
    parser.add_argument('--image_dir', type=str, required=True, help='Path to folder with images to label')
    parser.add_argument('--output_csv', type=str, default='labels.csv', help='CSV file to save labels')
    args = parser.parse_args()

    label_images(args.image_dir, args.output_csv)
