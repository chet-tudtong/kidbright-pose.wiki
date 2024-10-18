# การเขียนโปรแกรมเพื่อใช้งาน AI
การเขียนโปรแกรม เพื่อใช้งาน AI บน KidBright board ซึ่งมี CPU เป็น V831 นั้น สามารถใช้ได้ 2 ภาษาหลัก ๆ คือ
1. Python โดยเรียกใช้ MaixPy3 API
2. C โดยเรียกใช้ libmaix API

# หลักการทำงาน AI บน KidBright board
หลักการทำงานของ AI ของ MaixPy3 และ libmaix จะแบ่งเป็น 2 ส่วน คือ
1. Model เป็น neural network ทำหน้าที่เป็น feature extraction ทำงานโดย NPU ของ V831
2. Decoder เป็น postprocessing ทำหน้าที่เปลี่ยน output ที่ได้จาก model ให้เป็นข้อมูลที่ต้องการ ทำงานโดย CPU ของ V831

# Model ที่ใช้ได้
Model ที่ใช้นี้ ทำงานในส่วนของ NPU ซึ่งต้องอยู่ในรูปแบบของ awnn ดังนั้น 
การใช้ AI model บน KidBright board โดยใช้ Python ผ่าน MaixPy3 นั้น มีหลักการดังนี้
1. พัฒนา model บน desktop ให้เรียบร้อย
2. แปลง model.pt ให้เป็น onnx หรือ ncnn
3. แปลง onnx หรือ ncnn ให้เป็น awnn โดยใช้ online tool (maixhub.com) จะได้ model.bin และ model.param
4. นำ model.bin และ model.param มาใช้บน KidBright board

ตัวอย่างของการ นำ AI model มาใช้บน V831 ได้จาก [Deploy models to V831](https://wiki.sipeed.com/ai/en/deploy/v831.html#)
จากตัวอย่างจะใช้ MaixPy3 API สามารถเรียกใช้งานได้จาก Python

# การใช้งาน pose detection
ในการใช้งาน model ต่าง ๆ นั้น MaixPy3 และ libmaix ได้เตรียม decoder ไว้ให้บางส่วนแล้ว เช่น ctc, license_plate_location, retina face, yolo
แต่ในส่วนของ pose detection นั้น มี decoder ให้เฉพาะ libmaix ไม่มีใน MaixPy3 ดังนั้น เพื่อให้ง่าย เราจะใช้ libmaix และตัวอย่างใน libmaix เป็นแนวทาง โดยตัวอย่างจะอยู่ที่ path: examples/nn_pose

จาก code ตัวอย่าง เราต้องการ 3 files คือ
1. model_int8.bin
2. model_int8.param
3. center_weight.bin

โดยทั้ง 3 files นี้ไม่มีให้ แต่ถ้าดูจากส่วนของ decoder แล้ว จะเห็นว่า model ต้องการ input ขนาด 192x192 และให้ output 4 ตัว คือ heatmap, center, reg, offset ซึ่งมีขนาด 48x48 ซึ่งจะสอดคล้องกับ model "MoveNet"

ดังนั้น เราจะใช้ model จาก [movenet.pytorch](https://github.com/chet-tudtong/movenet.pytorch.git)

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


# Deploy
สิ่งที่ได้จากขั้นตอนก่อนหน้าคือ excutable file สำหรับเรียกใช้ pose model (movenet) ส่วนตัว model เราจะได้มาจาก การนำ movenet model ไป convert ให้เป็น awnn format ก่อนจึงจะสามารถเรียกใช้ด้วย code นี้ได้ สามารถศึกษาขั้นตอนได้จาก หน้า wiki ของ [movenet.pytorch](https://github.com/chet-tudtong/movenet.pytorch.git) จากนั้น copy dist folder ไปยัง KidBright board และนำ model ที่ convert แล้ว มาใส่ใน folder dist จากนั้น eject KidBright board แล้ว reboot KidBrigth แล้วสั่ง run pose detection ด้วยคำสั่ง


    ./start_app.sh


ณ ตอนนี้แม้ว่าทุกอย่างจะดูราบรื่น แต่ก็ไม่สามารถ run pose detection ได้ โดยเกิด error ในขั้นตอนของการ forward model ซึ่งเป็น code ส่วนที่ไม่ได้เปิดเผย ทำให้ยากในการทำความเข้าใจปัญหา

<img width="492" alt="Screenshot 2567-09-24 at 20 24 34" src="https://github.com/user-attachments/assets/d2f918bc-4f26-4ec2-a4f0-ac42f627bf6c">


## แนวทางการแก้ไข
อาจต้องลองตรวจสอบ code ในส่วนของ decoder ที่ไม่ได้ปกปิด และ code ของ [movenet.pytorch](https://github.com/chet-tudtong/movenet.pytorch.git) ว่าเหมือนหรือต่างกันอย่างไร ซึ่งอาจช่วยให้พบจุดที่แตกต่าง และอาจเข้าใจได้ว่า ต้องแก้ไขอย่างไรถึงจะใช้งานได้

