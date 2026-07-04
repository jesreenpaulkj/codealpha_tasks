const recordButton = document.getElementById('record-button');
const stopButton = document.getElementById('stop-button');
const recordingStatus = document.getElementById('recording-status');
const recordedAudioInput = document.getElementById('recorded-audio-input');
const liveUploadHint = document.getElementById('live-upload-hint');
const videoPreview = document.getElementById('live-video-preview');

const inputModeSelect = document.querySelector('select[name="input_mode"]');
const uploadBlock = document.getElementById('upload-block');
const recordBlock = document.getElementById('record-block');
const sampleBlock = document.getElementById('sample-block');
const startSessionButton = document.getElementById('start-session-button');
const endSessionButton = document.getElementById('end-session-button');
const sessionPanel = document.getElementById('session-panel');
const sessionTakes = document.getElementById('session-takes');
const bgModeSelect = document.getElementById('bg-mode');
const bgAccent1 = document.getElementById('bg-accent-1');
const bgAccent2 = document.getElementById('bg-accent-2');

let mediaRecorder;
let recordedChunks = [];
let sessionActive = false;
let sessionTakeIndex = 0;
const sessionBlobs = [];
let mediaStream = null;

function updateInputBlocks() {
  const mode = inputModeSelect.value;
  uploadBlock.style.display = mode === 'upload' ? 'block' : 'none';
  recordBlock.style.display = mode === 'record' ? 'block' : 'none';
  sampleBlock.style.display = mode === 'sample' ? 'block' : 'none';
}

if (inputModeSelect) {
  inputModeSelect.addEventListener('change', updateInputBlocks);
  updateInputBlocks();
}

async function saveRecordingToServer(blob, name) {
  const formData = new FormData();
  formData.append('video_blob', blob);
  formData.append('filename', name);
  try {
    await fetch('/save_recording', { method: 'POST', body: formData });
  } catch (e) {
    console.error('Failed to save recording to server:', e);
  }
}

if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
  recordButton.addEventListener('click', async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: true });
      mediaStream = stream;
      if (videoPreview) {
        videoPreview.style.display = 'block';
        videoPreview.srcObject = stream;
      }

      mediaRecorder = new MediaRecorder(stream, { mimeType: 'video/webm' });
      recordedChunks = [];
      mediaRecorder.addEventListener('dataavailable', event => {
        if (event.data.size > 0) recordedChunks.push(event.data);
      });

      mediaRecorder.addEventListener('stop', async () => {
        const videoBlob = new Blob(recordedChunks, { type: 'video/webm' });
        
        // Stop the camera feed
        if (mediaStream) {
          mediaStream.getTracks().forEach(track => track.stop());
          if (videoPreview) videoPreview.style.display = 'none';
        }

        if (sessionActive) {
          const takeName = `take-${Date.now()}.webm`;
          sessionBlobs.push({ name: takeName, blob: videoBlob });
          addTakeToList(takeName, videoBlob);
          await saveRecordingToServer(videoBlob, takeName);
          recordingStatus.textContent = `Take ${++sessionTakeIndex} captured and saved.`;
        } else {
          const fileName = `recording_${Date.now()}.webm`;
          const file = new File([videoBlob], fileName, { type: 'video/webm' });
          const dataTransfer = new DataTransfer();
          dataTransfer.items.add(file);
          recordedAudioInput.files = dataTransfer.files;
          
          recordingStatus.textContent = 'Saving recording...';
          await saveRecordingToServer(videoBlob, fileName);
          recordingStatus.textContent = 'Recording complete and saved to gallery. Ready to predict.';
        }
      });

      mediaRecorder.start();
      recordButton.disabled = true;
      stopButton.disabled = false;
      recordingStatus.textContent = 'Recording in progress (Camera + Voice)...';
      liveUploadHint.textContent = 'Speak into your microphone and look at the camera. Click Stop when done.';
    } catch (error) {
      console.error(error);
      recordingStatus.textContent = 'Camera/Microphone access denied or unavailable.';
      recordButton.disabled = true;
      stopButton.disabled = true;
    }
  });

  stopButton.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
      mediaRecorder.stop();
      recordButton.disabled = false;
      stopButton.disabled = true;
    }
  });
} else {
  if (recordingStatus) {
    recordingStatus.textContent = 'Live recording is not supported in this browser.';
  }
  if (recordButton) recordButton.disabled = true;
  if (stopButton) stopButton.disabled = true;
}

if (startSessionButton && endSessionButton) {
  startSessionButton.addEventListener('click', () => {
    sessionActive = true;
    sessionTakeIndex = 0;
    sessionBlobs.length = 0;
    if (sessionTakes) sessionTakes.innerHTML = '';
    if (sessionPanel) sessionPanel.style.display = 'block';
    startSessionButton.disabled = true;
    endSessionButton.disabled = false;
    recordingStatus.textContent = 'Session started — make multiple takes.';
  });

  endSessionButton.addEventListener('click', () => {
    sessionActive = false;
    startSessionButton.disabled = false;
    endSessionButton.disabled = true;
    recordingStatus.textContent = `Session ended — ${sessionBlobs.length} takes available. Refresh to see them in Gallery.`;
  });
}

function addTakeToList(name, blob) {
  if (!sessionTakes) return;
  const li = document.createElement('li');
  const meta = document.createElement('div');
  meta.className = 'take-meta';
  meta.textContent = name;
  const actions = document.createElement('div');
  actions.className = 'take-actions';
  const attach = document.createElement('button');
  attach.className = 'take-btn small';
  attach.textContent = 'Attach';
  attach.addEventListener('click', (e) => {
    e.stopPropagation();
    const file = new File([blob], name, { type: 'video/webm' });
    const dt = new DataTransfer();
    dt.items.add(file);
    recordedAudioInput.files = dt.files;
    recordingStatus.textContent = `${name} attached to form.`;
  });
  const download = document.createElement('a');
  download.className = 'take-btn small';
  download.textContent = 'Download';
  download.href = URL.createObjectURL(blob);
  download.download = name;
  actions.appendChild(attach);
  actions.appendChild(download);
  li.appendChild(meta);
  li.appendChild(actions);
  li.addEventListener('click', () => {
    const file = new File([blob], name, { type: 'video/webm' });
    const dt = new DataTransfer();
    dt.items.add(file);
    recordedAudioInput.files = dt.files;
    recordingStatus.textContent = `${name} attached to form.`;
  });
  sessionTakes.appendChild(li);
}

function hexToRgb(hex) {
  const clean = hex.replace('#','');
  const bigint = parseInt(clean, 16);
  return [(bigint >> 16) & 255, (bigint >> 8) & 255, bigint & 255];
}

function applyBgSettings() {
  const mode = bgModeSelect ? bgModeSelect.value : 'subtle';
  const a1 = bgAccent1 ? bgAccent1.value : '#45b0ff';
  const a2 = bgAccent2 ? bgAccent2.value : '#7f5dff';
  const [r1,g1,b1] = hexToRgb(a1);
  const [r2,g2,b2] = hexToRgb(a2);
  document.documentElement.style.setProperty('--r1', r1);
  document.documentElement.style.setProperty('--g1', g1);
  document.documentElement.style.setProperty('--b1', b1);
  document.documentElement.style.setProperty('--r2', r2);
  document.documentElement.style.setProperty('--g2', g2);
  document.documentElement.style.setProperty('--b2', b2);
  document.documentElement.style.setProperty('--accent-1', a1);
  document.documentElement.style.setProperty('--accent-2', a2);
  document.body.classList.remove('bg-vibrant','bg-subtle');
  if (mode === 'vibrant') document.body.classList.add('bg-vibrant');
  else if (mode === 'subtle') document.body.classList.add('bg-subtle');
}

if (bgModeSelect) bgModeSelect.addEventListener('change', applyBgSettings);
if (bgAccent1) bgAccent1.addEventListener('input', applyBgSettings);
if (bgAccent2) bgAccent2.addEventListener('input', applyBgSettings);
applyBgSettings();

// Chart.js Rendering
if (window.HISTORY_DATA && Object.keys(window.HISTORY_DATA).length > 0) {
  const canvas = document.getElementById('historyChart');
  if (canvas) {
    const ctx = canvas.getContext('2d');
    const labels = window.HISTORY_DATA.loss.map((_, i) => 'Epoch ' + (i+1));
    new Chart(ctx, {
      type: 'line',
      data: {
        labels: labels,
        datasets: [
          { label: 'Train Loss', data: window.HISTORY_DATA.loss, borderColor: '#45b0ff', backgroundColor: 'transparent', tension: 0.3 },
          { label: 'Val Loss', data: window.HISTORY_DATA.val_loss, borderColor: '#7f5dff', backgroundColor: 'transparent', tension: 0.3 },
          { label: 'Train Acc', data: window.HISTORY_DATA.accuracy, borderColor: '#33d17a', backgroundColor: 'transparent', tension: 0.3 },
          { label: 'Val Acc', data: window.HISTORY_DATA.val_accuracy, borderColor: '#ff6b6b', backgroundColor: 'transparent', tension: 0.3 }
        ]
      },
      options: {
        responsive: true,
        plugins: {
          title: { display: true, text: 'Training History', color: '#d6e2ff' },
          legend: { labels: { color: '#d6e2ff' } }
        },
        scales: {
          x: { ticks: { color: '#9bb0d2' }, grid: { color: 'rgba(255,255,255,0.05)' } },
          y: { ticks: { color: '#9bb0d2' }, grid: { color: 'rgba(255,255,255,0.05)' } }
        }
      }
    });
  }
}

if (window.EVAL_DATA && window.EVAL_DATA.cm && window.CLASSES_DATA) {
  const canvas = document.getElementById('cmChart');
  if (canvas) {
    const ctxCm = canvas.getContext('2d');
    const classes = window.CLASSES_DATA;
    const cm = window.EVAL_DATA.cm;
    
    const datasets = classes.map((predictedClass, pIdx) => {
      return {
        label: 'Predicted ' + predictedClass,
        data: classes.map((trueClass, tIdx) => cm[tIdx][pIdx]),
        backgroundColor: `hsl(${pIdx * 360/classes.length}, 70%, 60%)`
      };
    });

    new Chart(ctxCm, {
      type: 'bar',
      data: {
        labels: classes.map(c => 'True ' + c),
        datasets: datasets
      },
      options: {
        responsive: true,
        plugins: {
          title: { display: true, text: 'Confusion Matrix (Stacked)', color: '#d6e2ff' },
          legend: { labels: { color: '#d6e2ff' } }
        },
        scales: {
          x: { stacked: true, ticks: { color: '#9bb0d2' }, grid: { color: 'rgba(255,255,255,0.05)' } },
          y: { stacked: true, ticks: { color: '#9bb0d2', stepSize: 1 }, grid: { color: 'rgba(255,255,255,0.05)' } }
        }
      }
    });
  }
}
