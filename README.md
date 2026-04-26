# Emotion-Aware SAC Music Recommendation - Real Project Version

This version removes manual emotion selection.

Expected setup:
1. Put your Spotify CSV in this folder as: spotify_data.csv
2. Clone EmoNet into this folder as: emonet/
3. Put the pretrained EmoNet 8-class checkpoint at: emonet/pretrained/emonet_8.pth

Official EmoNet repo:
https://github.com/face-analysis/emonet

Run:
pip install -r requirements.txt
streamlit run app.py

Dataset expected columns:
artist_name, track_name, popularity, genre, danceability, energy, speechiness,
acousticness, instrumentalness, valence, tempo

The app:
- Captures webcam
- Uses EmoNet for direct valence-arousal prediction
- Recommends 3 songs
- Takes one exclusive status per song: Played fully / Played partially / Skipped early
- Takes rating per song
- Captures webcam again
- Computes reward
- Stores real transition into custom SAC replay buffer
- Updates SAC online from real feedback transitions
- Shows evaluation dashboard
