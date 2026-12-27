// Numbers read like the same sentence with the number in words.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { build } from "../src/build.ts";
import { G2P } from "../src/g2p.ts";

const same: Record<string, string> = {
  es: `el siglo XX = el siglo veinte
    el siglo V = el siglo quinto
    los siglos XV y XVI, en fin = los siglos quince y dieciséis, en fin
    los siglos XV, XVI y XVII = los siglos quince, dieciséis y diecisiete
    siglos XIX-XX = siglos diecinueve-veinte
    SIGLO XX = siglo veinte
    Felipe VI y Letizia = felipe sexto y letizia
    Alfonso XIII e Isabel II. = alfonso trece e isabel segunda.
    yo vi a felipe vi = yo ví a felipe ví
    Cuesta 3,75 € = cuesta tres con setenta y cinco euros
    Cuesta 1.250,50 €. = cuesta mil doscientos cincuenta con cincuenta euros.
    a 2,05 € el kilo = a dos con cero cinco euros el kilo
    son 3,00 € y 1,00 € = son tres euros y un euro
    $4,20 = cuatro con veinte dólares
    mide 1,80 m = mide uno coma ochenta metros
    un 72,5 % = un setenta y dos coma cinco por ciento
    2,05 y 3,141 = dos coma cero cinco y tres coma uno cuatro uno
    1 €, 1 kg y 21 euros = un euro, un kilo y veintiún euros
    a 1 °C = a un grado
    son 1 mesa = son uno mesa`,
  ca: `el segle XX = el segle vint
    segles XIX i XX = segles dinou i vint
    un segle i mig = un segle i mig
    UN SEGLE I MIG = un segle i mig
    Jaume I i Pere III = jaume primer i pere tercer
    val 3,75 € = val tres amb setanta-cinc euros
    fa 1,80 m = fa u coma vuitanta metres
    1 kg = un quilo`,
  gl: `o século XX = o século vinte
    custa 3,75 € = custa tres con setenta e cinco euros`,
  pt: `o século XX = o século vinte
    D. João VI = d. joão sexto
    custa 3,75 € = custa três euros e setenta e cinco cêntimos
    custa R$ 2,50 = custa dois reais e cinquenta centavos`,
  it: `nel XX secolo = nel ventesimo secolo
    tra XV e XVI secolo = tra quindicesimo e sedicesimo secolo
    Luigi XIV = luigi quattordicesimo
    costa 3,75 € = costa tre euro e settantacinque
    costa 1,50 € = costa un euro e cinquanta`,
  fr: `au XXe siècle = au vingtième siècle
    aux XIXe et XXe siècles = aux dix-neuvième et vingtième siècles
    Louis XIV et François Ier = louis quatorze et françois premier
    il coûte 3,75 € = il coûte trois euros soixante-quinze
    il mesure 1,80 m = il mesure un virgule quatre-vingts mètres`,
  de: `1 € und 1 kg = ein euro und ein kilogramm
    101 € = einhundertein euro`,
};

const wasm = readFileSync(new URL("../dist/g2p.wasm", import.meta.url));
for (const [language, text] of Object.entries(same)) {
  test(`${language}: numbers read like their words`, async () => {
    const g = await G2P.load(wasm, build(language));
    const pairs = text.split("\n").map((l) => l.trim().split(" = ") as [string, string]);
    assert.deepEqual(pairs.map(([a]) => [a, g.ipa(a)]), pairs.map(([a, b]) => [a, g.ipa(b)]));
  });
}
