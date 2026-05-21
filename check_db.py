
import sqlite3
import os

db_path = 'road_accident.db'
if os.path.exists(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM processed_frames LIMIT 5")
    rows = cursor.fetchall()
    print("Processed Frames Sample:")
    for row in rows:
        print(row)
    
    cursor.execute("SELECT * FROM video_tasks ORDER BY id DESC LIMIT 5")
    tasks = cursor.fetchall()
    print("\nVideo Tasks Sample:")
    for task in tasks:
        print(task)
    conn.close()
else:
    print("Database not found")
