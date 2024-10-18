# การเขียนโปรแกรมเพื่อใช้งาน AI
การเขียนโปรแกรม เพื่อใช้งาน AI บน KidBright board ซึ่งมี CPU เป็น V831 นั้น สามารถใช้ได้ 2 ภาษาหลัก ๆ คือ
1. Python โดยเรียกใช้ MaixPy3 API
2. C โดยเรียกใช้ libmaix API

# หลักการเรียกใช้งาน AI
โดยหลักการ การใช้งาน AI ของ MaixPy3 และ libmaix จะแบ่งเป็น 2 ส่วน คือ
1. Model เป็น neural network ทำหน้าที่เป็น feature extraction ทำงานโดย NPU ของ V831
2. Decoder เป็น postprocessing ทำหน้าที่เปลี่ยน output ที่ได้จาก model ให้เป็นข้อมูลที่ต้องการ ทำงานโดย CPU ของ V831

# การ convert model
Model ที่ใช้นี้ ทำงานในส่วนของ NPU ซึ่งต้องอยู่ในรูปแบบของ awnn ดังนั้น 
การใช้ AI model บน KidBright board โดยใช้ Python ผ่าน MaixPy3 นั้น มีหลักการดังนี้
1. พัฒนา model บน desktop ให้เรียบร้อย
2. แปลง model.pt ให้เป็น onnx หรือ ncnn
3. แปลง onnx หรือ ncnn ให้เป็น awnn โดยใช้ online tool (maixhub.com) จะได้ model.bin และ model.param
4. นำ model.bin และ model.param มาใช้บน KidBright board

ตัวอย่างของการ นำ AI model มาใช้บน V831 ได้จาก https://wiki.sipeed.com/ai/en/deploy/v831.html#
จากตัวอย่างจะใช้ MaixPy3 API สามารถเรียกใช้งานได้จาก Python

# การใช้งาน pose detection
ในการใช้งาน model ต่าง ๆ นั้น MaixPy3 และ libmaix ได้เตรียม decoder ไว้ให้บางส่วนแล้ว เช่น ctc, license_plate_location, retina face, yolo
แต่ในส่วนของ pose detection นั้น มี decoder ให้เฉพาะ libmaix ไม่มีใน MaixPy3 ดังนั้น เพื่อให้ง่าย เราจะใช้ libmaix และตัวอย่างใน libmaix เป็นแนวทาง โดยตัวอย่างจะอยู่ที่ path: examples/nn_pose

จากตัวอย่าง เราต้องการ 3 files คือ
1. model_int8.bin
2. model_int8.param
3. center_weight.bin
ซึ่งไม่มีให้ แต่ถ้าดูจากส่วนของ decoder แล้ว จะเห็นว่า model ต้องการ input ขนาด 192x192 และให้ output 4 ตัว คือ heatmap, center, reg, offset ซึ่งมีขนาด 48x48 ซึ่งจะสอดคล้องกับ model "MoveNet"

ดังนั้น เราจะใช้ model จาก https://github.com/fire717/movenet.pytorch.git

# ขั้นตอนการ compile code สำหรับ V831
## 1. Clone the repository:
    git clone https://github.com/chet-tudtong/kidbright-pose.git


update submodule  

    cd kidbright-pose
    git submodule update --init --recursive

## 2. Download toolchain 
    wget https://github.com/sipeed/libmaix/releases/download/v0.1.0/toolchain-sunxi-musl-pack-2021-01-09.tar.xz
หรือ  
    
    curl -L -O https://github.com/sipeed/libmaix/releases/download/v0.1.0/toolchain-sunxi-musl-pack-2021-01-09.tar.xz

## 3. สร้าง development environments (Ubuntu 20.04)
    ./run_docker.sh

## 4. compile ตัวอย่าง
### go to the project
    cd ./v831/examples/nn_pose
  
  
### clean all temporary files
    python3 project.py distclean
  
  
### config toolchain
    python3 project.py --toolchain /opt/toolchain-sunxi-musl/toolchain/bin --toolchain-prefix arm-openwrt-linux-muslgnueabi- config
  
  
### build the project
    python3 project.py build

จะได้ output อยู่ใน "dist" folder ประกอบด้วย lib folder, nn_pose และ start_app.sh

 