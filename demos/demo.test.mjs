import test from "node:test";
import assert from "node:assert/strict";
import { validateClip, review, exportCsv, csvCell } from "./marine.mjs";
import { distanceMetres, decide } from "./geo.mjs";
test("clip metadata boundaries", () => {
  const clip = {bytes: 50*1024*1024, seconds:60,type:"video/mp4"};
  assert.equal(validateClip(clip),true);
  for (const change of [{bytes:0},{bytes:Infinity},{bytes:clip.bytes+1},{seconds:61},{seconds:NaN},{type:"text/plain"}]) assert.equal(validateClip({...clip,...change}),false);
});
test("review preserves original candidate", () => {
  const original={seconds:5,taxon:"unknown",evidence:"Synthetic silhouette",decision:"pending"};
  const result=review(original,"amended","Manual review","fish");
  assert.equal(result.taxon,"unknown"); assert.equal(result.amendedTaxon,"fish"); assert.equal(original.decision,"pending");
  assert.throws(()=>review(original,"amended","","invalid"));
});
test("CSV quotes values and guards formula-like cells", () => {
  assert.equal(csvCell('a"b'),'"a""b"');
  assert.equal(csvCell(" =1+1"),"\"' =1+1\"");
  assert.match(exportCsv([{seconds:5,taxon:"fish",evidence:"demo",decision:"confirmed"}]),/confirmed/);
});
test("distance is symmetric, finite and handles the dateline", () => {
  assert.equal(distanceMetres(0,0,0,0),0);
  assert.ok(Math.abs(distanceMetres(0,179.9,0,-179.9)-22239)<20);
  assert.equal(distanceMetres(51,0,52,0),distanceMetres(52,0,51,0));
  assert.throws(()=>distanceMetres(91,0,0,0));
});
test("proximity incorporates reported uncertainty", () => {
  assert.equal(decide({distance:70,accuracy:20,radius:100}),"inside");
  assert.equal(decide({distance:95,accuracy:20,radius:100}),"uncertain");
  assert.equal(decide({distance:130,accuracy:20,radius:100}),"outside");
  assert.equal(decide({distance:10,accuracy:-1,radius:100}),"unknown");
  assert.equal(decide({distance:NaN,accuracy:10,radius:100}),"unknown");
  assert.equal(decide({preview:true}),"preview");
});
