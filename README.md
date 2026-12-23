# Mobile Quality Inspection System (YOLO + OpenCV)

เว็บแอปพลิเคชันตรวจสอบคุณภาพชิ้นงานผ่านกล้องโทรศัพท์มือถือ (Mobile-First Quality Inspection System) ใช้ **Ultralytics YOLO** และ **OpenCV** ประมวลผลจริงบน Python FastAPI Backend พร้อมระบบ **เทรนโมเดล 10 ภาพ** ในหน้าตั้งค่า, ระบบ **ตรวจสอบความถูกต้อง 10 ข้อ**, บันทึกฐานข้อมูล **SQLite + Supabase Cloud** และรองรับการ Deploy หน้าเว็บขึ้น **Vercel**

---

## จุดเด่นของระบบ

1. **Mobile-First Factory QC UI** — ดีไซน์เรียบง่าย สะอาด เป็นมืออาชีพ ไม่มีกราฟิกไซไฟ แสดงสถานะชัดเจนด้วยสีเขียว (`OK`), แดง (`NG`), เหลือง (`REVIEW`) พร้อมเมนูด้านล่างบนมือถือ (Home / Inspect / History / Settings) และ Sidebar บนคอมพิวเตอร์
2. **Scale-Invariant Defect Inspection (รองรับการถ่ายใกล้-ไกลจากกล้องมือถือ)** — โหมด `Defect-Only` แยกการตรวจจุดเสียออกจากการวัดขนาดพิกเซล เพื่อให้ถ่ายภาพจากระยะใกล้หรือไกลได้โดยไม่เกิดผล NG ปลอม พร้อมกรอบสี่เหลี่ยมสีเขียว (`OK`) และสีแดง (`NOK`) แสดงตำแหน่งจริงบนภาพ
3. **10-Image Model Trainer ในหน้า Settings** — ถ่ายหรืออัปโหลดภาพชิ้นงานอย่างน้อย 10 ภาพ วาดกรอบสี่เหลี่ยมชี้จุดปกติ (`OK`) และจุดเสีย (`Scratch`, `Crack`, `Dent`, `Missing Part`, `Surface Defect`, `Misalignment`) ระบบจะสร้างทั้ง:
   - **Scale-Invariant OpenCV Reference Model (SIFT/ORB + Homography + Patch Features)** ทำงานได้ทันทีแม้ระยะกล้องเปลี่ยน
   - **Multi-Scale Augmented Ultralytics YOLO (`weights/best.pt`)** จำลองภาพระยะใกล้-ไกลและแสงหลายระดับแล้วเทรนจริง
4. **10-Point Verification Engine** — ตรวจสอบผลลัพธ์ด้วยกฎ Python ครบทั้ง 10 ข้อ (Fact Checking, Contradiction Detection, Logic Error, Calculation, Missing Information, Consistency, Risk Assessment, Output Verification, Critical Review, Final Re-Inspection)
5. **Zero Mock / Honest QC Policy** — หากยังไม่ได้เทรนโมเดลหรือยังไม่มี `weights/best.pt` ระบบจะแจ้งเตือนชัดเจนและไม่ตัดสินเป็น `OK` หรือสร้างกรอบจำลองเด็ดขาด
6. **SQLite + Supabase + Vercel Ready** — จัดเก็บในเครื่องด้วย SQLite พร้อม Sync ข้อมูลขึ้น Supabase และรองรับการเปิดหน้าเว็บผ่าน Vercel HTTPS

---

## โครงสร้างโปรเจกต์

```text
ai-vision-inspection-system/
├── frontend/                  # Mobile-First Web UI (Deploy ขึ้น Vercel ได้ทันที)
│   ├── index.html             # Dashboard (Pass Rate Donut, KPI, Trend, Recent)
│   ├── inspection.html        # Camera Capture + Inspection Pipeline
│   ├── result.html            # Detailed Report + 10-Point Verification + PDF
│   ├── history.html           # Search & Filter History (OK / NG / REVIEW)
│   ├── settings.html          # 10-Image Trainer, Product Standards, YOLO/OpenCV, Cloud
│   ├── css/style.css
│   └── js/
├── backend/                   # Python FastAPI + YOLO + OpenCV
│   ├── main.py
│   ├── api/
│   ├── services/
│   │   ├── yolo_detector.py
│   │   ├── opencv_processor.py
│   │   ├── training_service.py
│   │   ├── measurement.py
│   │   ├── decision_engine.py
│   │   ├── verification.py
│   │   ├── pdf_exporter.py
│   │   └── supabase_sync.py
│   ├── database/db.py
│   ├── uploads/
│   ├── results/
│   └── training_data/
├── weights/                   # วาง best.pt หรือสร้างอัตโนมัติจากการเทรน 10 ภาพ
├── supabase/schema.sql        # SQL สำหรับสร้างตารางและ RLS บน Supabase
├── vercel.json
├── requirements.txt
└── run.bat
```

---

## วิธีติดตั้งและเปิดใช้งานบน Windows

### 1. ติดตั้งไลบรารี Python
```powershell
pip install -r requirements.txt
```

### 2. เปิดใช้งานเซิร์ฟเวอร์ (1-Click)
ดับเบิลคลิกไฟล์ `run.bat` หรือรันใน PowerShell:
```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
เปิดเบราว์เซอร์บนคอมพิวเตอร์ไปที่:
- หน้าเว็บแอป: `http://localhost:8000`
- เอกสาร API: `http://localhost:8000/docs`

---

## วิธีเชื่อมต่อโทรศัพท์มือถือกับ Backend ผ่าน Wi-Fi วงเดียวกัน

1. เชื่อมต่อคอมพิวเตอร์ Windows และโทรศัพท์มือถือให้อยู่ใน **Wi-Fi วงเดียวกัน**
2. รัน `run.bat` แล้วดูเลข IP ของคอมพิวเตอร์ (เช่น `http://192.168.1.50:8000`)
3. หาก Windows Firewall แจ้งเตือน ให้กด **Allow access** สำหรับ Private Network (Port `8000`)
4. **กรณีเปิดกล้องสดผ่านมือถือ (สำคัญเรื่อง HTTPS):**
   - เบราว์เซอร์ Android Chrome และ iOS Safari บังคับให้ใช้ **HTTPS** หรือ `localhost` สำหรับเปิดกล้องสด (`getUserMedia`)
   - **วิธีที่แนะนำ (ใช้งานจริงดีที่สุด):**
     1. Deploy โปรเจกต์นี้ขึ้น **Vercel** (ระบบตั้ง `vercel.json` ให้เรียบร้อยแล้ว — Vercel ให้ HTTPS อัตโนมัติ)
     2. บนเครื่อง Windows ที่รัน `run.bat` ให้เปิด HTTPS Tunnel ไปที่พอร์ต 8000 เช่นด้วย Cloudflare Tunnel:
        ```powershell
        cloudflared tunnel --url http://localhost:8000
        ```
     3. เปิดเว็บจาก Vercel บนมือถือ -> ไปที่ **Settings -> Backend & Supabase** -> วาง URL จาก Cloudflare Tunnel แล้วกดบันทึก
   - **วิธีใช้ผ่าน Wi-Fi ตรงๆ (`http://192.168.x.x:8000`):**
     - เปิดเว็บได้ทันที และใช้ปุ่ม **"กล้องมือถือ (Native)"** หรือ **"เลือกจาก Gallery"** ซึ่งทำงานได้บนมือถือทั้ง Android และ iOS โดยไม่ต้องใช้ HTTPS

---

## วิธีตั้งค่า Supabase

1. เปิด **Supabase SQL Editor** ของโปรเจกต์ `ai-vision-inspection-system`
2. คัดลอกคำสั่งทั้งหมดในไฟล์ `supabase/schema.sql` แล้วกด **Run**
3. ระบบได้ตั้งค่า Supabase URL และ Publishable Key เริ่มต้นไว้แล้วใน `Settings -> Backend & Supabase` และสามารถกดปุ่ม **ทดสอบ Supabase** เพื่อยืนยันการเชื่อมต่อ

---

## วิธีเทรนโมเดล 10 ภาพในหน้า Settings

1. ไปที่หน้า **Settings -> เทรนโมเดล (10 ภาพ)**
2. กดถ่ายภาพหรือเลือกภาพชิ้นงานจริงอย่างน้อย **10 ภาพ** (แนะนำ: ภาพชิ้นงานปกติ `OK` ประมาณ 4–5 ภาพ และภาพที่มีจุดเสีย `NG` 5–6 ภาพ)
3. บนแต่ละภาพ ใช้นิ้วหรือเมาส์ลากกรอบสี่เหลี่ยม:
   - เลือก **วาดกรอบ OK (จุดปกติ)** -> กรอบสีเขียว
   - เลือก **วาดกรอบ NOK (จุดเสีย)** + เลือกประเภทตำหนิ -> กรอบสีแดง
4. กด **บันทึกภาพตัวอย่างนี้** จนครบอย่างน้อย 10 ภาพ
5. กด **เริ่มเทรนโมเดล (Start Training)** ระบบจะเทรนทั้ง Scale-Invariant Reference Model และ Ultralytics YOLO (`weights/best.pt`) ให้อัตโนมัติ
