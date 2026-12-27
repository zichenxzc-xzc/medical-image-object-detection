# epochs=150 version
from ultralytics import YOLO

model = YOLO('yolov5su.pt')  #foundation model
results = model.train(
    #path & output settings
    data='configs/vindr_yolo.yaml',
    project='runs', #save result
    name='exp',

    #image & batch settings
    imgsz=640,
    epochs=150,
    batch=16,   #higher=faster training but need more GPU memory
    workers=8,  #higher=faster data loading, but too many can slow things down

    #hardware settings
    device=0,
    cache=True, #load all training images into RAM before training. Faster training bcs images don't need to be read from disk each epoch 
    
    #performance settings
    plots=True,
    amp=False,

    #optimizer & learning rate settings
    optimizer='SGD',   
    lr0=0.005,      #initial lr,, small = slower but more stable convergence
    lrf=0.01,       #final lr = lr0 * lrf
    cos_lr=True,   #instead of linear decrease, LR decreases smoothly along a cosine curve
    patience=30,    #early stopping patience, if validation metrics don't improve for 30 epochs, training stops early. prevent overfitting

    #data augmentation settings
    augment=True,   #apply random transformations to training images
    mosaic=1.0,     #combine 4 images into 1, help detect small objects
    mixup=0.1,      #mixup blend two images together, improve generalization and help with rare classes by mixing their features
  #  copy_paste=0.3, #copy objects from one image and paste them into another, good for small/rare objects (works on segmentation)
)
print("Training finished!")
