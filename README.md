# kbali1297.github.io

Personal website: https://kbali1297.github.io/

## Google Analytics

All seven HTML pages, including the legacy pages, load the shared
[consent controls](analytics-consent.js), which use Kartik's Google Analytics 4
measurement ID `G-PNFNRWYQWT`. The inherited Analytics ID and Search Console
verification tags have been removed. Google Analytics is loaded only after
explicit acceptance or a previously saved, unexpired acceptance.

The homepage and tailored pages share one Web data stream for
`https://kbali1297.github.io`. No separate stream is needed for each page path.

To find or replace the measurement ID:

1. Open https://analytics.google.com/ and choose **Start measuring**. If you
   already have an Analytics account, use **Admin > Create > Property**.
2. Create a Google Analytics 4 property for the website, choosing your reporting
   time zone and completing the setup prompts.
3. Create a **Web** data stream for `https://kbali1297.github.io`.
4. Under **Admin > Data streams**, open that stream and copy its **Measurement
   ID**, which starts with `G-`. The measurement ID is public, not an API secret.
5. To change the ID, update `measurementId` in `analytics-consent.js`. Do not add
   Google's unconditional installation snippet to individual pages: it would
   bypass the consent controls. New pages should include `/analytics-consent.css`
   and the deferred `/analytics-consent.js` script, as the existing pages do.
6. Deploy the changes through GitHub Pages. Local edits alone do not update the
   public website.

After deployment, visit the site and open **Reports > Realtime** in Analytics to
check collection. Standard reports can take 24-48 hours to populate. Use the
**Pages and screens** report with **Page path and screen class** selected to
compare `/`, `/about/`, `/home/`, `/me/`, and `/research/`. Do not group by page
title when comparing these versions: they share the title "Kartik Bali".
Accept analytics on the website when testing collection. Ad blockers or withheld
consent can prevent visits from appearing.

Historical traffic sent to the previous owner's property does not automatically
appear in a new property.

### Consent behavior

- No Analytics script, collection request or cookieless consent ping is sent
  before acceptance. Closing the banner without choosing does not opt in.
- Accept and Reject have equal prominence. Rejecting leaves the website usable.
- The choice is stored in first-party local storage for 180 days and is shared
  by all page paths on this origin. Expired or invalid choices require consent
  again on the next page load. Storage failures are reported and fail closed.
- The always-available **Privacy settings** button reopens the controls.
  Withdrawing acceptance disables collection, deletes this site's `_ga` cookies,
  and reloads the page to remove Analytics event listeners. Existing tabs
  synchronize changes through the browser's storage event.
- Advertising storage, advertising personalization and Google signals are
  disabled. Analytics cookie lifetime is limited to 180 days.
- The banner provides analytics-specific information and a contact address.
  This is not a complete legal/privacy audit. Review Google Analytics account
  retention and data-processing settings and any required full privacy notice.
  Existing Google Fonts requests are separate and are not controlled by this
  analytics consent setting.

To check changes locally, serve this directory with `python -m http.server 8000`
and visit `http://localhost:8000/` (not a `file://` URL). In browser developer
tools, verify there are no requests to `googletagmanager.com` or
`google-analytics.com` before acceptance or after rejection. Accept, visit a
tailored page, then withdraw via Privacy settings and verify tracking stops.
Use a clean browser profile or clear the `kartik-analytics-consent-v1` local
storage entry to repeat the first-visit test.

## Google Search Console

Search Console is separate from Analytics: it reports Google Search impressions,
clicks, and indexing. To configure it, open https://search.google.com/search-console,
add a **URL prefix** property for `https://kbali1297.github.io/`, and verify it
using your own HTML tag on the homepage. Do not restore the inherited verification
token. Review **Settings > Users and permissions** and ownership verification
details if the property has previously been shared.
