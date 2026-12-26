# Broadcast, film and web video as training data: law and sources

Checked 2026-12-26. This is a reading of public sources, not legal advice.

## EU and Spain

The claim "TDM is allowed for commercial training only with lawful access and no opt-out" is correct in substance. Directive 2019/790 Art. 4(1) covers "reproductions and extractions of lawfully accessible works", Art. 4(3) removes it where the rightholder has "expressly reserved" the use, and recital 18 names metadata and website terms as ways to do so. Spain implements this in Art. 67 of Real Decreto-ley 24/2021 (BOE-A-2021-17910), which also subjects kept copies to data protection law (Art. 67.2).

Three limits matter to us. The exception covers copying for mining; it does not license the recording or its redistribution. Copies may be kept only as long as mining needs them. Whether it covers training generative models is open: the German Federal Court of Justice referred Kneschke v LAION (I ZR 281/25) to the EU Court of Justice on 17 December 2026, and in Like Company v Google (C-250/25) the Advocate General advised on 3 November 2026 that the training questions are inadmissible, so that case may not settle it. The Hamburg appeal court (10 December 2025) had held that the exception does apply to building an AI training set.

## Broadcasters

"Most major broadcasters explicitly reserve their rights against AI scraping" is only partly supported by what we read. EITB and the Dutch archive Beeld en Geluid name AI crawlers in robots.txt. EITB's legal notice also bars commercial use and building new products from its content. CRTVG's notice forbids reproduction and "tratamento informático" without written permission. RTVE's notice reserves reproduction rights in general terms. We found no AI-specific or TDM wording in the robots.txt of RTVE, 3Cat, CRTVG, TVP or NPO. The 3Cat notice page did not yield its text, and Polskie Radio was not readable. A general reservation may or may not count as an opt-out; that is one of the open questions. Default: broadcaster audio is not used without a licence.

## United States

The claim is correct in substance. Bartz v Anthropic (N.D. Cal. 2025) found training on books fair use but keeping a library of pirated copies not. Kadrey v Meta (N.D. Cal. 2025) found for Meta on the evidence presented, and said market dilution could change the result. The Third Circuit affirmed on 29 September 2026 that Ross's copying of Thomson Reuters headnotes for a legal research tool was not fair use; law firm summaries say it left generative AI open (seen as search extracts only, the pages refused us).

## Public domain in Spain

Film copyright lasts 70 years after the death of the last co-author (LPI Art. 28), sound recordings 70 years from publication (Art. 119), audiovisual recordings and broadcasts 50 years (Arts. 125, 127). An old broadcast can be free as a broadcast while its script is still protected, so age alone does not clear it.

## Consequence

The TDM exception is not a licence, so it does not give us what a CC0 or CC BY source gives: a clear basis for releasing weights under Apache-2.0 or MIT. Order of preference stays CC0 and public domain, then CC BY with attribution. A CC licence covers copyright and says nothing about voice or privacy rights, which is one more reason to ship blended voices. YouTube's terms bar automated access except with permission or where law allows, so CC BY videos should come from published datasets, not our own scraping.
