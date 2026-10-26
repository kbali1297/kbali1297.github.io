(() => {
  'use strict';

  const measurementId = 'G-PNFNRWYQWT';
  const storageKey = 'kartik-analytics-consent-v1';
  const consentLifetime = 180 * 24 * 60 * 60 * 1000;
  const disableKey = `ga-disable-${measurementId}`;
  let analyticsScript = null;
  let storageError = false;

  window[disableKey] = true;

  const controls = document.createElement('div');
  controls.id = 'analytics-privacy';
  controls.innerHTML = `
    <button type="button" id="analytics-settings" aria-controls="analytics-consent"
      aria-expanded="false">Privacy settings</button>
    <section id="analytics-consent" aria-labelledby="analytics-consent-title" hidden>
      <h2 id="analytics-consent-title" tabindex="-1">Optional analytics</h2>
      <p>May I use Google Analytics to understand visits to this website?
        If you accept, Google receives page views, interactions such as link clicks
        and downloads, and browser/device information, using analytics cookies.
        Analytics stays off unless you accept. Rejecting does not affect the website.</p>
      <details>
        <summary>Privacy details</summary>
        <p>This analytics is managed by Kartik Bali
          (<a href="mailto:kartikbali1297@gmail.com">kartikbali1297@gmail.com</a>).
          Google processes this information and may transfer it outside the EEA.
          See <a href="https://policies.google.com/privacy" target="_blank"
          rel="noopener noreferrer">Google's privacy policy (opens in a new tab)</a>.
          Advertising storage, advertising personalization and Google signals are disabled.</p>
        <p>Your choice is stored only in this browser for 180 days and applies to
          all pages on this website. Analytics cookies are limited to 180 days.
          Use Privacy settings at any time to change your choice. Rejecting after
          accepting stops future collection, removes this site's Google Analytics
          cookies and reloads the page. It does not erase data already sent to Google.</p>
      </details>
      <p id="analytics-consent-status" role="status" aria-live="polite"></p>
      <div class="analytics-actions">
        <button type="button" id="analytics-reject">Reject analytics</button>
        <button type="button" id="analytics-accept">Accept analytics</button>
        <button type="button" id="analytics-close" hidden>Keep current choice</button>
      </div>
    </section>`;
  document.body.append(controls);

  const panel = document.getElementById('analytics-consent');
  const settings = document.getElementById('analytics-settings');
  const title = document.getElementById('analytics-consent-title');
  const status = document.getElementById('analytics-consent-status');
  const close = document.getElementById('analytics-close');

  function readChoice() {
    let raw;
    try {
      raw = window.localStorage.getItem(storageKey);
      storageError = false;
    } catch (error) {
      console.error('Cannot read analytics consent. Analytics remains disabled.', error);
      storageError = true;
      return null;
    }
    if (raw === null) return null;
    let saved;
    try {
      saved = JSON.parse(raw);
    } catch (error) {
      console.error('Invalid analytics consent. A new choice is required.', error);
      return null;
    }
    if (!saved || !['granted', 'denied'].includes(saved.choice) ||
        !Number.isFinite(saved.expiresAt)) {
      console.error('Invalid analytics consent record. A new choice is required.');
      return null;
    }
    return saved.expiresAt > Date.now() ? saved.choice : null;
  }

  function clearAnalyticsCookies() {
    const domains = [''];
    const parts = window.location.hostname.split('.');
    while (parts.length > 1) {
      domains.push(parts.join('.'), `.${parts.join('.')}`);
      parts.shift();
    }
    for (const cookie of document.cookie.split(';')) {
      const name = cookie.trim().split('=')[0];
      if (!/^_ga(?:_|$)/.test(name)) continue;
      for (const domain of domains) {
        document.cookie = `${name}=; Max-Age=0; Path=/` +
          (domain ? `; Domain=${domain}` : '');
      }
    }
  }

  function stopAnalytics() {
    window[disableKey] = true;
    const wasLoaded = analyticsScript !== null;
    if (analyticsScript) analyticsScript.remove();
    clearAnalyticsCookies();
    return wasLoaded;
  }

  function startAnalytics() {
    if (analyticsScript) return;
    window[disableKey] = false;
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    window.gtag('consent', 'default', {
      analytics_storage: 'granted',
      ad_storage: 'denied',
      ad_user_data: 'denied',
      ad_personalization: 'denied'
    });
    window.gtag('js', new Date());
    window.gtag('config', measurementId, {
      allow_google_signals: false,
      allow_ad_personalization_signals: false,
      cookie_expires: consentLifetime / 1000,
      cookie_update: false,
      cookie_domain: window.location.hostname
    });
    analyticsScript = document.createElement('script');
    analyticsScript.async = true;
    analyticsScript.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
    analyticsScript.onerror = () => {
      window[disableKey] = true;
      console.error('Google Analytics could not load. It may be blocked by the browser.');
      status.textContent = 'Analytics could not load. Your saved choice is unchanged.';
    };
    document.head.append(analyticsScript);
  }

  function showPanel(show, focus = false) {
    panel.hidden = !show;
    settings.setAttribute('aria-expanded', String(show));
    if (focus) (show ? title : settings).focus();
  }

  function synchronize() {
    const choice = readChoice();
    close.hidden = choice === null;
    status.textContent = storageError
      ? 'Browser storage is unavailable. Analytics is off; a choice cannot be remembered.'
      : choice === 'granted' ? 'Current choice: analytics accepted.'
      : choice === 'denied' ? 'Current choice: analytics rejected.'
      : 'No analytics consent is currently saved.';
    if (choice === 'granted') {
      startAnalytics();
    } else if (stopAnalytics()) {
      // Reloading also removes the Google script's event listeners after withdrawal.
      window.location.reload();
      return;
    }
    showPanel(choice === null);
  }

  function saveChoice(choice) {
    if (choice === 'denied') stopAnalytics();
    try {
      window.localStorage.setItem(storageKey, JSON.stringify({
        choice,
        expiresAt: Date.now() + consentLifetime
      }));
    } catch (error) {
      stopAnalytics();
      console.error('Cannot save analytics consent. Analytics is disabled on this page.', error);
      status.textContent = 'Your choice could not be saved. Analytics is off on this page. ' +
        "Clear this site's browser data to remove any previously saved consent.";
      close.hidden = true;
      showPanel(true);
      return;
    }
    if (analyticsScript && window[disableKey]) {
      window.location.reload();
      return;
    }
    synchronize();
    settings.focus();
  }

  settings.addEventListener('click', () => {
    if (panel.hidden) {
      synchronize();
      showPanel(true, true);
    } else {
      showPanel(false, true);
    }
  });
  close.addEventListener('click', () => showPanel(false, true));
  document.getElementById('analytics-accept').addEventListener('click', () => saveChoice('granted'));
  document.getElementById('analytics-reject').addEventListener('click', () => saveChoice('denied'));
  window.addEventListener('storage', event => {
    if (event.key === storageKey || event.key === null) synchronize();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) synchronize();
  });
  synchronize();
})();
