"""
Flask web application for the Music Recommendation System.
Run AFTER training:  python app.py
Then open:  http://127.0.0.1:5000
"""

from flask import Flask, request, jsonify, render_template_string
from recommender import MusicRecommender
import os

app = Flask(__name__)
rec = MusicRecommender()

# ── Load model on startup ──
try:
    rec.load_model()
    print("✅ Model loaded — server ready")
except FileNotFoundError:
    print("⚠️  No saved model found. Run  python train.py  first!")

# ─────────────────────────────────────────────────────────────
# HTML template (single-file, no separate templates/ folder)
# ─────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🎵 Music Recommender</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif;
         background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
         min-height: 100vh; color: #e0e0e0; padding: 20px; }
  .container { max-width: 800px; margin: 0 auto; }
  h1 { text-align: center; font-size: 2.5rem; margin-bottom: 8px;
       background: linear-gradient(90deg,#e94560,#0f3460,#533483);
       -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .subtitle { text-align:center; color:#aaa; margin-bottom:30px; }
  .card { background:rgba(255,255,255,0.05); border-radius:16px;
          padding:24px; margin-bottom:20px;
          border:1px solid rgba(255,255,255,0.1);
          backdrop-filter:blur(10px); }
  h2 { color:#e94560; margin-bottom:16px; font-size:1.2rem; }
  input, select { width:100%; padding:12px; margin:8px 0;
                  background:rgba(255,255,255,0.1); border:1px solid rgba(255,255,255,0.2);
                  border-radius:8px; color:#fff; font-size:1rem; }
  input::placeholder { color:#888; }
  button { width:100%; padding:14px; margin-top:12px;
           background:linear-gradient(90deg,#e94560,#533483);
           border:none; border-radius:8px; color:#fff;
           font-size:1rem; font-weight:bold; cursor:pointer;
           transition:opacity .2s; }
  button:hover { opacity:.85; }
  .results { margin-top:20px; }
  .song-card { background:rgba(255,255,255,0.07); border-radius:10px;
               padding:14px 18px; margin:8px 0;
               border-left:4px solid #e94560;
               display:flex; justify-content:space-between; align-items:center; }
  .song-info .title { font-weight:bold; font-size:1rem; }
  .song-info .artist { color:#aaa; font-size:.9rem; margin-top:2px; }
  .score { background:rgba(233,69,96,.2); color:#e94560;
           padding:4px 10px; border-radius:20px; font-size:.85rem; font-weight:bold; }
  .stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:12px; }
  .stat-box { background:rgba(255,255,255,0.07); border-radius:10px;
              padding:16px; text-align:center; }
  .stat-box .num { font-size:1.8rem; font-weight:bold; color:#e94560; }
  .stat-box .lbl { color:#aaa; font-size:.85rem; margin-top:4px; }
  #status { text-align:center; color:#aaa; padding:20px; }
  .error { color:#e94560; text-align:center; padding:12px; }
  .slider-row { display:flex; align-items:center; gap:12px; margin:6px 0; }
  .slider-row label { width:160px; font-size:.9rem; color:#ccc; }
  .slider-row input[type=range] { flex:1; margin:0; }
  .slider-row span { width:35px; text-align:right; font-size:.9rem; color:#e94560; }
</style>
</head>
<body>
<div class="container">
  <h1>🎵 Music Recommender</h1>
  <p class="subtitle">AI-powered music recommendations using Content-Based &amp; Collaborative Filtering</p>

  <!-- Stats -->
  <div class="card" id="stats-card">
    <h2>📊 Dataset Stats</h2>
    <div class="stats" id="stats-content"><p id="status">Loading…</p></div>
  </div>

  <!-- Search by song name -->
  <div class="card">
    <h2>🔍 Recommend by Song Name</h2>
    <input type="text" id="songInput" placeholder="Type a song name (e.g. Song_0001)">
    <input type="number" id="numRecs" value="8" min="1" max="20" placeholder="Number of recommendations">
    <button onclick="searchBySong()">Get Recommendations</button>
    <div class="results" id="songResults"></div>
  </div>

  <!-- Search by features -->
  <div class="card">
    <h2>🎛️ Recommend by Audio Features</h2>
    <div class="slider-row"><label>Danceability</label>
      <input type="range" id="f_dance" min="0" max="1" step="0.01" value="0.5"
             oninput="document.getElementById('v_dance').textContent=this.value">
      <span id="v_dance">0.5</span></div>
    <div class="slider-row"><label>Energy</label>
      <input type="range" id="f_energy" min="0" max="1" step="0.01" value="0.5"
             oninput="document.getElementById('v_energy').textContent=this.value">
      <span id="v_energy">0.5</span></div>
    <div class="slider-row"><label>Valence (mood)</label>
      <input type="range" id="f_valence" min="0" max="1" step="0.01" value="0.5"
             oninput="document.getElementById('v_valence').textContent=this.value">
      <span id="v_valence">0.5</span></div>
    <div class="slider-row"><label>Tempo (BPM)</label>
      <input type="range" id="f_tempo" min="60" max="200" step="1" value="120"
             oninput="document.getElementById('v_tempo').textContent=this.value">
      <span id="v_tempo">120</span></div>
    <div class="slider-row"><label>Acousticness</label>
      <input type="range" id="f_acoustic" min="0" max="1" step="0.01" value="0.3"
             oninput="document.getElementById('v_acoustic').textContent=this.value">
      <span id="v_acoustic">0.3</span></div>
    <button onclick="searchByFeatures()">Find Matching Songs</button>
    <div class="results" id="featureResults"></div>
  </div>
</div>

<script>
// Load stats on page load
fetch('/api/stats').then(r=>r.json()).then(data=>{
  const el = document.getElementById('stats-content');
  if(data.error){ el.innerHTML=`<p class="error">${data.error}</p>`; return; }
  el.innerHTML = Object.entries(data).map(([k,v])=>
    `<div class="stat-box"><div class="num">${v}</div>
     <div class="lbl">${k.replace(/_/g,' ')}</div></div>`).join('');
}).catch(()=>{
  document.getElementById('stats-content').innerHTML='<p class="error">Could not load stats</p>';
});

function renderCards(recs, containerId){
  const el = document.getElementById(containerId);
  if(!recs||recs.length===0){el.innerHTML='<p class="error">No recommendations found.</p>';return;}
  el.innerHTML = recs.map((r,i)=>`
    <div class="song-card">
      <div class="song-info">
        <div class="title">${i+1}. ${r.song}</div>
        <div class="artist">${r.artist}${r.genre?' · '+r.genre:''}</div>
      </div>
      <span class="score">${(r.similarity_score*100).toFixed(1)}%</span>
    </div>`).join('');
}

function searchBySong(){
  const song = document.getElementById('songInput').value.trim();
  const n    = document.getElementById('numRecs').value || 8;
  if(!song){alert('Please enter a song name');return;}
  document.getElementById('songResults').innerHTML='<p id="status">Searching…</p>';
  fetch(`/api/recommend/song?name=${encodeURIComponent(song)}&n=${n}`)
    .then(r=>r.json()).then(d=>{
      if(d.error){document.getElementById('songResults').innerHTML=`<p class="error">${d.error}</p>`;}
      else renderCards(d.recommendations,'songResults');
    });
}

function searchByFeatures(){
  const features = {
    danceability:     parseFloat(document.getElementById('f_dance').value),
    energy:           parseFloat(document.getElementById('f_energy').value),
    valence:          parseFloat(document.getElementById('f_valence').value),
    tempo:            parseFloat(document.getElementById('f_tempo').value),
    acousticness:     parseFloat(document.getElementById('f_acoustic').value),
  };
  document.getElementById('featureResults').innerHTML='<p id="status">Finding songs…</p>';
  fetch('/api/recommend/features',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({features, n:8})
  }).then(r=>r.json()).then(d=>{
    if(d.error){document.getElementById('featureResults').innerHTML=`<p class="error">${d.error}</p>`;}
    else renderCards(d.recommendations,'featureResults');
  });
}
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────────────────────
# API routes
# ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/api/stats')
def stats():
    try:
        return jsonify(rec.get_stats())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommend/song')
def recommend_song():
    name = request.args.get('name', '')
    n    = int(request.args.get('n', 10))
    if not name:
        return jsonify({'error': 'Please provide a song name'}), 400
    try:
        results = rec.recommend_by_song(name, n)
        if not results:
            return jsonify({'error': f"Song '{name}' not found. Try a different name."}), 404
        return jsonify({'recommendations': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recommend/features', methods=['POST'])
def recommend_features():
    data     = request.get_json()
    features = data.get('features', {})
    n        = data.get('n', 10)
    try:
        results = rec.recommend_by_features(features, n)
        return jsonify({'recommendations': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)