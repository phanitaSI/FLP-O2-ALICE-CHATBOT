import subprocess
import itertools
import pandas as pd
import ast
import sys
import datetime

# กำหนดโครงสร้าง Chunking Parameters ทั้งหมดที่สร้างจาก Indexing Pipeline
strategies = ["standard", "code_preserving"]
chunk_sizes = [300, 500, 800, 1200, 1700]
overlap_ratios = [0.10, 0.20]

# สร้างรายชื่อ chunk_type ให้ตรงกับชื่อ Directory ใน ChromaDB
chunk_types = []
for strat in strategies:
    for size in chunk_sizes:
        for ratio in overlap_ratios:
            overlap = int(size * ratio)
            chunk_types.append(f"{strat}_cs{size}_co{overlap}")

# รวม chunk_type เดิม (ถ้ามี)
chunk_types.extend(["header_based"])

# เพิ่ม 'mode' เข้าไปใน Grid Search
grid_configs = {
    'mode': ["advance", "graphrag", "baseline"],
    'chunk_type': chunk_types, 
    'alpha': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    'top_k': [5],
    'rerank_k': [3],
    'semantic_th': [0.6]
}

keys, values = zip(*grid_configs.items())
grid = [dict(zip(keys, v)) for v in itertools.product(*values)]

final_reports = []

for i, setting in enumerate(grid):
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"\n{'='*60}")
    print(f"Experiment {i+1}/{len(grid)} [{now}]")
    print(f"Parameters Testing: {setting}")
    print(f"{'='*60}")
    
    cmd = [
        "python", "-u", "eval_worker_based.py",
        "--mode", setting['mode'],
        "--chunk_type", setting['chunk_type'],
        "--alpha", str(setting['alpha']),
        "--top_k", str(setting['top_k']),
        "--rerank_k", str(setting['rerank_k']),
        "--semantic_th", str(setting['semantic_th'])
    ]

    full_output = []
    try:
        # ใช้ Popen เพื่อเปิดท่อเชื่อมต่อ stdout/stderr แบบ Real-time
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, # รวม Error เข้ากับ Output ปกติ
            text=True,
            bufsize=1 # Line buffering
        )

        # อ่านผลลัพธ์ทีละบรรทัดขณะที่ Worker กำลังรัน
        for line in process.stdout:
            # print ไปที่หน้าจอหลักทันที
            print(f"  [Worker]: {line}", end="")
            full_output.append(line)
            # บังคับให้หน้าจอ Jupyter/Terminal อัปเดตบรรทัดใหม่ทันที
            sys.stdout.flush()

        # รอจนกว่า Process จะจบ
        process.wait()
        output_str = "".join(full_output)

        # ตรวจสอบสถานะหลังรันเสร็จ
        if process.returncode == 0:
            if "SUMMARY_START|" in output_str:
                # ดึงข้อมูล Summary
                parts = output_str.split("SUMMARY_START|")
                summary_data = parts[1].split("|SUMMARY_END")[0]
                summary_dict = ast.literal_eval(summary_data.strip())
                
                report_row = {**setting, **summary_dict}
                final_reports.append(report_row)
                # บันทึกสรุปผลเปรียบเทียบ
                pd.DataFrame(final_reports).to_csv("summary_output_06112026.csv", index=False)
                
                print(f"\n Success: Binary Score = {summary_dict.get('avg_binary', 0):.2f}")
            else:
                print("\n Worker finished but no SUMMARY_START tag found.")
        else:
            print(f"\n Worker failed with Exit Code: {process.returncode}")

    except Exception as e:
        print(f"\n Error during execution: {e}")

print("\n" + "#"*30)
print(f"\n ---ALL EXPERIMENTS COMPLETED!--- [{datetime.datetime.now()}]")
print("#"*30)

