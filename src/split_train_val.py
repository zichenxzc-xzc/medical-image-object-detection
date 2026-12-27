# Split train dataset of 15000 images into 90% train and 10% val_split
# Move the val images and labels into images/val_split and labels/val_split
import os
import random
import shutil
DATA_DIR = 'path/to/vinDr_yolo_640' #dataset folder
image_dir = f'{DATA_DIR}/images/train'
label_dir = f'{DATA_DIR}/labels/train'

if not os.path.exists(image_dir):
    print(f"Error: no such dir exists")
    exit()

#get all image filenames
images = [f for f in os.listdir(image_dir) if f.endswith('.png')]
print(f"Found {len(images)} images")

if len(images) == 0:
    print(f"Error: no such .png file")
    exit()

random.shuffle(images)

#split: 90% train, 10% val
split_point = int(0.9 * len(images))
train_images = images[:split_point] #13500
val_images = images[split_point:]   #1500

#move val images and their labels
for img in val_images:
    shutil.move(f'{image_dir}/{img}', f'{DATA_DIR}/images/val_split/{img}')
    #move corresponding label
    label = img.replace('.png', '.txt')
    shutil.move(f'{label_dir}/{label}', f'{DATA_DIR}/labels/val_split/{label}')
