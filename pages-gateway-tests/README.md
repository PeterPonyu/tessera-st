# Tests of the page

Playwright opens https://peterponyu.github.io/tessera-st/ and checks that

- the page opens, all links that matter are there, and the retired addresses `/results/`, `/methods/`, `/evidence/` and `/claims/` show the 404 page;
- nothing is on the page that must stay out: results, local paths, private repositories, other DOIs than the archives and the two published methods;
- the mosaic works by keyboard, has a text, and the page does not scroll sideways on a phone.

```bash
cd pages-gateway-tests
npm ci
npx playwright install chromium
npm test
SITE_URL=http://127.0.0.1:8000/tessera-st/ npm test   # a local copy
```
