const ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
const ACCEPTANCE_THRESHOLD = 10;

const byId = (id) => document.getElementById(id);
const homeView = byId('homeView');
const lessonView = byId('lessonView');
const letterGrid = byId('letterGrid');
const cameraVideo = byId('cameraVideo');
const captureCanvas = document.createElement('canvas');
captureCanvas.width = 480;
captureCanvas.height = 360;
const captureContext = captureCanvas.getContext('2d', { willReadFrequently: false });

let modelLetters = [];
let referenceLetters = [];
let completedLetters = new Set();
let signedIn = false;
let canAccessLessons = false;
let lessonsOpen = false;
let currentLesson = null;
let cameraStream = null;
let pollTimer = null;
let polling = false;
let belowThresholdSince = null;
let toastTimer = null;

async function saveCompleted(letter) {
  const response = await fetch('/api/progress', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ completed: [...completedLetters, letter] })
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Progress could not be saved.');
  completedLetters = new Set(result.completed);
}

function showToast(message) {
  const toast = byId('toast');
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 1700);
}

function renderHome() {
  letterGrid.replaceChildren();
  for (const letter of ALPHABET) {
    const supported = modelLetters.includes(letter) && referenceLetters.includes(letter);
    const done = completedLetters.has(letter);
    const card = document.createElement('button');
    card.type = 'button';
    card.className = `letter-card${done ? ' completed' : ''}`;
    card.setAttribute('aria-label', supported
      ? `${letter}${done ? ', lesson completed' : ', start lesson'}`
      : `${letter}, lesson unavailable`);
    card.disabled = !supported;
    card.innerHTML = `${done ? '<span class="card-check" aria-hidden="true">✓</span>' : ''}` +
      `<span class="letter">${letter}</span>` +
      `<span class="card-label">${done ? 'Completed' : supported ? 'Lesson' : 'Unavailable'}</span>`;
    if (supported) card.addEventListener('click', () => startLesson(letter));
    letterGrid.append(card);
  }
  const count = completedLetters.size;
  const percent = Math.round((count / ALPHABET.length) * 100);
  byId('completionCount').textContent = `${count} of ${ALPHABET.length} complete`;
  byId('completionPercent').textContent = `${percent}%`;
  byId('overallProgress').style.width = `${percent}%`;
  if (canAccessLessons && lessonsOpen) {
    byId('continueButton').textContent = count === 0 ? 'Start learning →' :
      count === ALPHABET.length ? 'Review your letters →' : 'Continue learning →';
  }
}

function updateAccessUI() {
  const lessonSection = byId('lessonSection');
  byId('homeButton').hidden = !canAccessLessons;
  lessonSection.hidden = !canAccessLessons || !lessonsOpen;
  if (!signedIn) {
    byId('accessMessage').textContent = 'Sign in or create an account to start learning.';
    byId('continueButton').hidden = false;
    byId('continueButton').textContent = 'Sign In or Create Account →';
  } else if (!canAccessLessons) {
    byId('accessMessage').textContent = 'Your account does not have permission to access lessons.';
    byId('continueButton').hidden = true;
  } else {
    byId('accessMessage').textContent = 'Practice each letter with a visual guide, then try it from memory. Your progress is saved to your account.';
    byId('continueButton').hidden = false;
    byId('continueButton').textContent = lessonsOpen
      ? 'Start learning →'
      : 'Open My Lessons →';
  }
}

async function showMyLessons() {
  if (!canAccessLessons) return;
  if (homeView.hidden) await showHome();
  lessonsOpen = true;
  updateAccessUI();
  renderHome();
  byId('lessonSection').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function SignIn() {
  byId('signInButton').addEventListener('click', () => {
     window.location.href = '/login.html';
  });
  byId('signOutButton').addEventListener('click', async () => {
    const signOutButton = byId('signOutButton');
    signOutButton.disabled = true;
    try {
      const response = await fetch('/api/auth/logout', { method: 'POST' });
      if (!response.ok) throw new Error('Sign out could not be completed.');
      setSignedIn(false);
      lessonsOpen = false;
      completedLetters.clear();
      updateAccessUI();
      await showHome();
    } catch (error) {
      console.error('Sign-out failed:', error);
      showToast(error instanceof Error ? error.message : 'Sign out could not be completed.');
    } finally {
      signOutButton.disabled = false;
    }
  });
}

function setSignedIn(isSignedIn, hasLessonAccess = false) {
  signedIn = Boolean(isSignedIn);
  canAccessLessons = signedIn && Boolean(hasLessonAccess);
  byId('signInButton').hidden = signedIn;
  byId('signOutButton').hidden = !signedIn;
  updateAccessUI();
}

async function loadAuthState() {
  try {
    const response = await fetch('/api/auth/session');
    if (!response.ok) throw new Error(`Session status request failed (${response.status}).`);
    const session = await response.json();
    setSignedIn(session.authenticated === true, session.can_access_lessons === true);
    completedLetters = new Set();
    if (canAccessLessons) {
      const progressResponse = await fetch('/api/progress');
      const progress = await progressResponse.json();
      if (!progressResponse.ok) {
        throw new Error(progress.error || 'Could not load saved progress.');
      }
      if (!Array.isArray(progress.completed) ||
          progress.completed.some((letter) => !ALPHABET.includes(letter))) {
        throw new Error('The saved progress response is invalid.');
      }
      completedLetters = new Set(progress.completed);
    }
  } catch (error) {
    console.error('Could not load sign-in status:', error);
    setSignedIn(false);
    completedLetters.clear();
    showToast('Could not check sign-in status.');
  }
}

async function showHome() {
  await stopCamera();
  lessonView.hidden = true;
  homeView.hidden = false;
  currentLesson = null;
  updateAccessUI();
  renderHome();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function setLessonStage() {
  const letter = currentLesson.letter;
  const memoryStage = currentLesson.stage === 2;
  byId('lessonTitle').textContent = `Letter ${letter}`;
  byId('lessonSubtitle').textContent = memoryStage
    ? 'Now show the sign from memory. The guide is hidden.'
    : 'Study the sign, then show it in the camera.';
  byId('practiceHeading').textContent = memoryStage ? `Recall ${letter}` : `Show us ${letter}`;
  byId('attemptPrompt').textContent = memoryStage ? `Show ${letter} from memory 4 times` : `Show ${letter} 4 times`;
  byId('referenceCard').hidden = memoryStage;
  byId('stepOne').classList.toggle('done', memoryStage);
  byId('stepOne').classList.toggle('active', !memoryStage);
  byId('stepTwo').classList.toggle('active', memoryStage);
  byId('stepTwo').classList.toggle('done', false);
  drawAttemptDots();
}

function drawAttemptDots() {
  const container = byId('attemptDots');
  container.replaceChildren();
  for (let index = 0; index < 4; index += 1) {
    const dot = document.createElement('span');
    dot.className = `attempt-dot${index < currentLesson.successes ? ' filled' : ''}`;
    container.append(dot);
  }
  byId('attemptCount').textContent = `${currentLesson.successes} / 4`;
}

function startLesson(letter) {
  if (!canAccessLessons) return;
  if (!modelLetters.includes(letter) || !referenceLetters.includes(letter)) {
    showToast(`The ${letter} lesson is not available in the current model.`);
    return;
  }
  void stopCamera();
  currentLesson = { letter, stage: 1, successes: 0, armed: true };
  belowThresholdSince = null;
  byId('lessonComplete').hidden = true;
  document.querySelector('.lesson-layout').hidden = false;
  document.querySelector('.lesson-footnote').hidden = false;
  byId('referenceLetter').textContent = letter;
  byId('referenceImage').alt = `Rendered MediaPipe hand skeleton for ASL letter ${letter}`;
  byId('referenceImage').src = `/api/reference/${letter}`;
  byId('imageLoading').classList.remove('loaded');
  byId('recognitionLabel').textContent = `Waiting for ${letter}`;
  byId('recognitionValue').textContent = 'Show the sign to begin';
  byId('attemptHint').textContent = 'After each accepted sign, lower your hand briefly before repeating.';
  setLessonStage();
  homeView.hidden = true;
  lessonView.hidden = false;
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function updateRecognition(result) {
  if (!currentLesson || !result) return;
  const letter = currentLesson.letter;
  if (!result.detected) {
    byId('recognitionLabel').textContent = 'Feedback';
    byId('recognitionValue').textContent = 'Place your left hand in view';
    if (!currentLesson.armed) {
      currentLesson.armed = true;
      belowThresholdSince = null;
      byId('attemptHint').textContent = 'Ready for the next repetition.';
    }
    byId('videoStatus').textContent = 'Place one hand in view';
    byId('videoStatus').hidden = false;
    return;
  }
  byId('videoStatus').hidden = true;
  const confidence = Number(result.probabilities?.[letter] || 0);
  byId('recognitionLabel').textContent = 'Feedback';

  const now = performance.now();
  if (!currentLesson.armed) {
    if (confidence < ACCEPTANCE_THRESHOLD) {
      if (belowThresholdSince === null) belowThresholdSince = now;
      if (now - belowThresholdSince >= 450) {
        currentLesson.armed = true;
        belowThresholdSince = null;
        byId('recognitionValue').textContent = 'Ready for the next sign';
        byId('attemptHint').textContent = 'Ready — show the sign again with your left hand.';
      } else {
        byId('recognitionValue').textContent = 'Lower your hand briefly';
        byId('attemptHint').textContent = 'Lower your hand briefly to prepare the next repetition.';
      }
    } else {
      belowThresholdSince = null;
      byId('recognitionValue').textContent = 'Keep your hand lowered';
      byId('attemptHint').textContent = 'Sign recognized. Lower your hand briefly before repeating.';
    }
    return;
  }

  if (confidence >= ACCEPTANCE_THRESHOLD) {
    byId('recognitionValue').textContent = 'Nice work!';
    registerSuccess();
  } else {
    byId('recognitionValue').textContent = confidence >= 8 ? 'Almost perfect' :
      confidence >= 4 ? 'Close — adjust your hand shape' : 'Try again';
    byId('attemptHint').textContent = confidence >= 8
      ? 'Almost there — make one small adjustment.'
      : confidence >= 4
        ? 'Close. Check your finger positions and try again.'
        : `Try the ${letter} hand shape again with your left hand.`;
  }
}

function registerSuccess() {
  currentLesson.successes += 1;
  currentLesson.armed = false;
  belowThresholdSince = null;
  drawAttemptDots();
  byId('recognitionLabel').textContent = 'Feedback';
  byId('recognitionValue').textContent = 'Great job — sign accepted';
  byId('attemptHint').textContent = 'Lower your hand before the next try.';
  showToast(`Nice! ${currentLesson.letter} recognized.`);

  if (currentLesson.successes < 4) return;
  if (currentLesson.stage === 1) {
    currentLesson.stage = 2;
    currentLesson.successes = 0;
    currentLesson.armed = false;
    belowThresholdSince = null;
    setLessonStage();
    byId('attemptHint').textContent = 'The guide is hidden. Lower your hand, then show the sign from memory four times.';
    showToast('Great work. The guide is hidden now.');
    return;
  }
  completeLesson();
}

async function completeLesson() {
  const letter = currentLesson.letter;
  if (canAccessLessons) {
    try {
      await saveCompleted(letter);
    } catch (error) {
      console.error('Could not save lesson progress:', error);
      showToast(error instanceof Error ? error.message : 'Progress could not be saved.');
    }
  } else {
    showToast('Sign in to save your progress.');
  }
  await stopCamera();
  document.querySelector('.lesson-layout').hidden = true;
  document.querySelector('.lesson-footnote').hidden = true;
  byId('completedLetter').textContent = letter;
  byId('lessonComplete').hidden = false;
  renderHome();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showToast('This browser cannot access a webcam. Open the app at localhost.');
    return;
  }
  try {
    byId('startCamera').disabled = true;
    byId('startCamera').textContent = 'Connecting…';
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
    });
    cameraVideo.srcObject = cameraStream;
    await cameraVideo.play();
    byId('videoStage').classList.add('active');
    byId('stopCamera').hidden = false;
    byId('cameraState').classList.add('live');
    byId('cameraState').innerHTML = '<i></i> CAMERA ON';
    byId('recognitionLabel').textContent = 'Looking for a hand…';
    polling = true;
    void pollFrame();
  } catch (error) {
    byId('startCamera').disabled = false;
    byId('startCamera').textContent = 'Turn on camera';
    showToast(error.name === 'NotAllowedError'
      ? 'Allow camera access in your browser to start the lesson.'
      : `Could not start the camera: ${error.message}`);
  }
}

async function pollFrame() {
  if (!polling || !cameraStream || !currentLesson || cameraVideo.readyState < 2) {
    if (polling) pollTimer = setTimeout(pollFrame, 200);
    return;
  }
  try {
    // CSS mirrors the preview only. Drawing the video element to canvas captures
    // the original camera pixels, preserving the model's trained orientation.
    captureContext.drawImage(cameraVideo, 0, 0, captureCanvas.width, captureCanvas.height);
    const jpeg = captureCanvas.toDataURL('image/jpeg', 0.68).split(',', 2)[1];
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: jpeg }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Prediction request failed.');
    updateRecognition(result);
  } catch (error) {
    byId('recognitionLabel').textContent = 'Recognition paused';
    byId('recognitionValue').textContent = '—';
    byId('attemptHint').textContent = error.message;
  }
  if (polling) pollTimer = setTimeout(pollFrame, 260);
}

async function stopCamera() {
  polling = false;
  clearTimeout(pollTimer);
  pollTimer = null;
  if (cameraStream) {
    for (const track of cameraStream.getTracks()) track.stop();
  }
  cameraStream = null;
  cameraVideo.srcObject = null;
  byId('videoStage').classList.remove('active');
  byId('stopCamera').hidden = true;
  byId('cameraState').classList.remove('live');
  byId('cameraState').innerHTML = '<i></i> CAMERA OFF';
  const start = byId('startCamera');
  start.disabled = false;
  start.textContent = 'Turn on camera';
}

async function initialize() {
  SignIn();
  await loadAuthState();
  byId('imageLoading').classList.remove('loaded');
  byId('referenceImage').addEventListener('load', () => byId('imageLoading').classList.add('loaded'));
  byId('referenceImage').addEventListener('error', () => {
    byId('imageLoading').textContent = 'Sign guide unavailable';
  });
  byId('homeButton').addEventListener('click', () => void showMyLessons());
  byId('backButton').addEventListener('click', () => void showHome());
  byId('returnHomeButton').addEventListener('click', () => void showHome());
  byId('startCamera').addEventListener('click', () => void startCamera());
  byId('stopCamera').addEventListener('click', () => void stopCamera());
  byId('continueButton').addEventListener('click', () => {
    if (!canAccessLessons) {
      if (!signedIn) window.location.href = '/login.html';
      return;
    }
    if (!lessonsOpen) {
      void showMyLessons();
      return;
    }
    const next = ALPHABET.find((letter) => modelLetters.includes(letter) &&
      referenceLetters.includes(letter) && !completedLetters.has(letter));
    if (next) startLesson(next);
    else letterGrid.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  byId('brandHome').addEventListener('click', (event) => {
    event.preventDefault();
    void showHome();
  });
  window.addEventListener('beforeunload', () => {
    if (cameraStream) for (const track of cameraStream.getTracks()) track.stop();
  });

  if (!canAccessLessons) {
    renderHome();
    return;
  }

  try {
    const response = await fetch('/api/health');
    const status = await response.json();
    if (!response.ok || !status.ready) throw new Error('The local model or lesson images are unavailable.');
    modelLetters = status.letters || [];
    referenceLetters = status.reference_letters || [];
    renderHome();
  } catch (error) {
    letterGrid.innerHTML = `<div class="app-error">${error.message}<br><small>Start the local server with <code>python asl_learning_app.py</code>.</small></div>`;
    byId('continueButton').disabled = true;
    byId('completionCount').textContent = 'Connect the local model to begin';
  }
}

void initialize();
