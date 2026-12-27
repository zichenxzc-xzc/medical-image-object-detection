from ultralytics import YOLO
model = YOLO('yolov5mu.pt')

results = model.train(
    data='configs/vindr_yolo.yaml',
    project='runs',
    name='exp',

    imgsz=640,
    epochs=200,
    batch=12,       #reduced from 16, medium model uses more memory
    workers=8,

    device=0,
    cache=False,    #change from T to F, slower but less memory

    plots=True,
    amp=False,

    optimizer='SGD',
    lr0=0.003,      #lower than 0.005 for larger model & stable training
    lrf=0.01,   #at ending, lr = lr0 * lrf = 0.00003, for fine-adjusting
    cos_lr=True,    #cosine curve, so smooth decrease
    momentum=0.937, #SGD optimizer's parameter, speed up convergence
    weight_decay=0.0005,    #prevent overfitting
    warmup_epochs=3,    #first 3 epochs: lr increase from 0 to lr0, so stable training at beginning
    warmup_momentum=0.8,    #lower than momentum 0.937
    warmup_bias_lr=0.1,
    patience=50,       #increased from 30, more patience for larger model

# ENHANCED DATA AUGMENTATION, help rare classes
    augment=True,
    mosaic=1.0,
    mixup=0.3,   #increased from 0.1, helps rare classes
    copy_paste=0.3,
    auto_augment='randaugment', #auto augmentation, more diverse than manually
    erasing=0.4,        #random erasing partial images
    hsv_h=0.015,        #hue augmentation by 1.5% 色调
    hsv_s=0.7,          #saturation 饱和度
    hsv_v=0.4,          #value 明度，图像亮度
    degrees=0.0,        #rotation, keep 0 for medical images not changing meanings
    translate=0.1,      #translation
    scale=0.5,          #scaling
    shear=0.0,          #剪切变形
    perspective=0.0,    #透视变换
    flipud=0.0,         #vertical flip, keep 0 for medical
    fliplr=0.5,         #horizontal flip, not big impact on medical images

# LOSS SETTINGS, 增益系数
    box=7.5,    #box loss gain
    cls=0.5,
    dfl=1.5,

    single_cls=False,   #multi-class detection, True if only two classes classification
    classes=None,       #train on all classes
    freeze=None,
    seed=0,
    deterministic=True, #确定性算法, slow but ensure every time operation results are same
    save=True,
    save_period=-1,     #save all checkpoints
    val=True,           #validate during training
    verbose=True,       #output training log
    
    close_mosaic=15,    #close mosaic augmentation in last 15 epochs (was 10) since 在训练后期会产生不自然样本，影响精细调整
    multi_scale=0.5,    #multi-scale training, +/- 50% of imgsz
    overlap_mask=True,
)
print("Training finished!")
