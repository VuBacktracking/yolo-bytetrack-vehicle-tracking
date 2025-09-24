Vehicle Tracking with YOLO and ByteTrack

This project implements a real-time vehicle detection and tracking system using YOLO for object detection and ByteTrack for multi-object tracking.
The system is designed to detect, track, and count vehicles in video footage, which can be useful for applications such as traffic monitoring, smart cities, and transportation analysis.

🚀 Features

Real-time vehicle detection using YOLO.

Multi-object tracking with ByteTrack.

Vehicle counting across frames.

Easy to run and extend for custom datasets.

Modular code for future improvements.

📂 Project Structure
aditya_badaria/
│── assets/                # Input videos and sample outputs
│── models/                # Model files (YOLO weights etc.)
│── main.py                # Entry point to run the tracker
│── utils/                 # Helper scripts
│── README.md              # Project documentation
│── report.pdf             # Detailed documentation & results

⚙️ Installation

Clone the repository:

git clone https://github.com/Aditya-Badaria/yolo-bytetrack-vehicle-tracking.git
cd yolo-bytetrack-vehicle-tracking


Install dependencies:

pip install -r requirements.txt

▶️ Usage

Run the tracker on a video:

python main.py --source assets/video/sample.mp4


Output video with vehicle tracking results will be saved in the results/ folder.

📊 Results

Vehicles are successfully detected and tracked across video frames.

ByteTrack ensures smooth and consistent multi-object tracking.

The system is able to maintain IDs for vehicles across frames, enabling counting and analysis.

📑 Documentation

A detailed report.pdf is included with:

Problem statement

Approach (YOLO + ByteTrack)

Implementation details

Evaluation metrics & results

Challenges faced and resolutions

🌐 Demo

A demo video is provided in the assets (or can be run locally using the instructions above).

📌 Future Work

Extend tracking to pedestrians and other objects.

Integrate dashboard for real-time monitoring.

Deploy as a web-based demo.

This project was implemented as part of my submission for Labellerr evaluation.