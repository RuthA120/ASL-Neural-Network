const loginForm = document.getElementById('loginForm');
const signupForm = document.getElementById('signupForm');
const signupPrompt = document.getElementById('signupPrompt');
const loginPrompt = document.getElementById('loginPrompt');
const authTitle = document.getElementById('authTitle');
const authStatus = document.getElementById('authStatus');

async function submitAuthForm(event, endpoint, usernameId, passwordId) {
  event.preventDefault();
  const form = event.currentTarget;
  const submitButton = form.querySelector('button[type="submit"]');
  submitButton.disabled = true;
  authStatus.textContent = '';

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        username: document.getElementById(usernameId).value,
        password: document.getElementById(passwordId).value
      })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'The request could not be completed.');

    if (endpoint === '/api/auth/signup') {
      signupForm.reset();
      document.getElementById('loginButton').click();
      authStatus.textContent = result.message;
    } else {
      window.location.assign('/');
    }
  } catch (error) {
    authStatus.textContent = error instanceof Error
      ? error.message
      : 'Could not reach the sign-in service.';
  } finally {
    submitButton.disabled = false;
  }
}

document.getElementById('signupButton').addEventListener('click', () => {
  loginForm.hidden = true;
  signupForm.hidden = false;
  signupPrompt.hidden = true;
  loginPrompt.hidden = false;
  authTitle.textContent = 'Sign Up';
});

document.getElementById('loginButton').addEventListener('click', () => {
  signupForm.hidden = true;
  loginForm.hidden = false;
  loginPrompt.hidden = true;
  signupPrompt.hidden = false;
  authTitle.textContent = 'Sign In';
});

loginForm.addEventListener('submit', (event) => {
  void submitAuthForm(event, '/api/auth/login', 'username', 'password');
});

signupForm.addEventListener('submit', (event) => {
  void submitAuthForm(event, '/api/auth/signup', 'newUsername', 'newPassword');
});
