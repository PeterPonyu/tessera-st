import { test, expect } from '@playwright/test';

// The published page, or any copy of it:  SITE_URL=http://127.0.0.1:8000/tessera-st/ npm test
const SITE = (process.env.SITE_URL || 'https://peterponyu.github.io/tessera-st/').replace(/\/?$/, '/');
const CODE = 'https://github.com/PeterPonyu/tessera-st';
const ARCHIVES = ['https://doi.org/10.5281/zenodo.23101190', 'https://doi.org/10.5281/zenodo.24303149'];
const METHODS = ['https://doi.org/10.1038/s41467-023-36796-3', 'https://doi.org/10.1038/s41467-022-29439-6']; // GraphST, STAGATE
const RETIRED = ['results/', 'methods/', 'evidence/', 'claims/'];

test.describe('links and addresses', () => {
  test('the page opens and asks search engines not to list it', async ({ page }) => {
    const answer = await page.goto(SITE);
    expect(answer?.status()).toBe(200);
    await expect(page.locator('h1')).toHaveCount(1);
    await expect(page.locator('meta[name="robots"]')).toHaveAttribute('content', /noindex/);
  });

  test('home, SCPortal, code and archives are linked', async ({ page }) => {
    await page.goto(SITE);
    for (const href of ['https://peterponyu.github.io/', 'https://peterponyu.github.io/scportal/', CODE, `${CODE}/tree/revision-r3/revision-r3`, ...ARCHIVES]) {
      await expect(page.locator(`a[href="${href}"]`).first(), href).toBeVisible();
    }
    const missing = await page.evaluate(() => [...document.querySelectorAll('a[href^="#"]')].map((a) => a.hash.slice(1)).filter((id) => !document.getElementById(id)));
    expect(missing).toEqual([]);
  });

  for (const address of RETIRED) {
    test(`/${address} stays closed and shows the 404 page of the site`, async ({ page }) => {
      const answer = await page.goto(SITE + address);
      expect(answer?.status()).toBe(404);
      await expect(page).toHaveTitle('Page not found · Tessera-ST');
      await expect(page.locator('main a').first()).toBeVisible();
    });
  }
});

test.describe('nothing goes out that must stay in', () => {
  test('no results, no local paths, no submission talk', async ({ request }) => {
    for (const file of ['', '404.html', 'page.js', 'mosaic.js', 'landing.css']) {
      const text = await (await request.get(SITE + file)).text();
      expect(text.match(/0\.022|0\.931|Spearman|unpublished results|causal law|32[×x]32|ARI 0\.|[ρϱ]|\brho\b|\/home\/[a-z]/i)?.[0], file).toBeUndefined();
      expect(text.match(/under review|submitted to|submit to|manuscript|preprint|\bintended\b|reviewer faq|portal inputs|bibtex/i)?.[0], file).toBeUndefined();
    }
  });

  test('only the archives and the two published methods as DOIs, no private repository', async ({ page }) => {
    await page.goto(SITE);
    const links = await page.locator('a[href]').evaluateAll((a) => a.map((x) => x.href));
    expect([...new Set(links.filter((u) => /doi\.org/.test(u)))].sort()).toEqual([...ARCHIVES, ...METHODS].sort());
    expect(links.filter((u) => /PeterPonyu\/HetCLOP/i.test(u))).toEqual([]);
  });

  test('every request stays on the site', async ({ page }) => {
    const others = [];
    page.on('request', (r) => { if (/^https?:/.test(r.url()) && !r.url().startsWith(new URL(SITE).origin)) others.push(r.url()); });
    await page.goto(SITE, { waitUntil: 'networkidle' });
    expect(others).toEqual([]);
  });
});

test.describe('the mosaic works for everyone', () => {
  test('by keyboard', async ({ page }) => {
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto(SITE);
    const said = page.locator('#state'), seen = page.locator('#seen'), before = await said.innerText();
    await page.locator('#n').focus();
    await page.keyboard.press('Home');
    await expect(said).not.toHaveText(before);
    await expect(seen).toContainText('stands for itself');
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('#nn')).toHaveText('1');
    await expect(seen).toContainText('takes in');
    const pin = page.locator('.pin'), place = await pin.getAttribute('style');
    await pin.focus();
    await page.keyboard.press('ArrowRight');
    await expect(pin).not.toHaveAttribute('style', place);
    await page.locator('input[value="types"]').check({ force: true });
    expect(errors).toEqual([]);
  });

  test('names, labels and texts for the drawings', async ({ page }) => {
    await page.goto(SITE);
    const nameless = await page.evaluate(() => [...document.querySelectorAll('a[href],button,input,[role=img]')].filter((e) => !(e.textContent.trim() || e.getAttribute('aria-label') || e.labels?.length)).map((e) => e.outerHTML.slice(0, 80)));
    expect(nameless).toEqual([]);
    const levels = await page.locator('h1,h2,h3').evaluateAll((h) => h.map((e) => +e.tagName[1]));
    expect(levels.every((l, i) => i === 0 || l <= levels[i - 1] + 1)).toBe(true);
    await expect(page.locator('html')).toHaveAttribute('lang', 'en');
    await expect(page.locator('.skip')).toHaveAttribute('href', '#main');
    await expect(page.locator('.cap')).toContainText('Drawing, not data');
  });

  for (const width of [1280, 768, 390, 320]) {
    test(`no sideways scrolling at ${width} px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 844 });
      await page.goto(SITE);
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
    });
  }
});
