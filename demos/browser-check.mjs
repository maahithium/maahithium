import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
const browser = await chromium.launch({headless:true});
try {
  await mkdir("screenshots",{recursive:true});
  const page = await browser.newPage({viewport:{width:1280,height:900},deviceScaleFactor:1});
  const errors=[];
  page.on("pageerror",err=>errors.push(err.message));
  await page.goto("http://127.0.0.1:8000/");
  assert.match(await page.locator("h1").textContent(), /Building systems/);
  assert.equal(await page.locator("article.project").count(), 7);
  await page.locator("img").scrollIntoViewIfNeeded();
  await page.waitForFunction(()=>document.querySelector("img").complete && document.querySelector("img").naturalWidth>0);
  for (const href of await page.locator("a[href='demos/']").evaluateAll(nodes=>nodes.map(n=>n.href))) {
    assert.equal((await page.request.get(href)).ok(), true);
  }
  await page.screenshot({path:"screenshots/portfolio-desktop.png",fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  await page.screenshot({path:"screenshots/portfolio-mobile.png",fullPage:true});
  await page.setViewportSize({width:1280,height:900});
  await page.goto("http://127.0.0.1:8000/demos/");
  await page.locator("#status").waitFor();
  await page.waitForFunction(()=>document.querySelector("#status").textContent.includes("Within radius"));
  await page.locator("#decision").selectOption("amended");
  await page.locator("#taxon").selectOption("fish");
  await page.locator("#notes").fill("Synthetic review: silhouette alone is not diagnostic.");
  await page.locator("#apply").click();
  assert.match(await page.locator("#review").textContent(),/amended.*fish/);
  const download = page.waitForEvent("download");
  await page.locator("#download").click();
  const file=await download;
  assert.equal(file.suggestedFilename(),"synthetic-observations.csv");
  assert.match(await readFile(await file.path(),"utf8"),/amended/);
  await page.locator("#distance").evaluate(el=>{el.value="95";el.dispatchEvent(new Event("input"));});
  assert.match(await page.locator("#status").textContent(),/Uncertain/);
  await page.screenshot({path:"screenshots/desktop.png",fullPage:true});
  await page.locator("#preview").check();
  assert.match(await page.locator("#status").textContent(),/Preview unlocked/);
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:"screenshots/mobile.png",fullPage:true});
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
  assert.deepEqual(errors,[]);
  console.log("Browser checks passed; desktop and mobile screenshots captured.");
} finally { await browser.close(); }
