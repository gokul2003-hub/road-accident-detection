import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database import SessionLocal, VideoTask, Event, ProcessedFrame

def main():
    db = SessionLocal()
    task = db.query(VideoTask).order_by(VideoTask.id.desc()).first()
    
    if not task:
        print("No tasks found in DB.")
        return

    print(f"--- Task {task.id} Summary ---")
    print(f"Status: {task.status}")
    print(f"Total Vehicles: {task.total_vehicles}")
    print(f"High Risk Events: {task.high_risk_count}")
    print(f"Accidents Detected: {task.accidents_detected}")
    
    print("\n--- Recent Events ---")
    events = db.query(Event).filter(Event.task_id == task.id).order_by(Event.id.desc()).limit(10).all()
    for e in events:
        print(f"[{e.time}] {e.type}: {e.message}")
        
    db.close()

if __name__ == "__main__":
    main()
