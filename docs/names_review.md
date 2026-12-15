# Name list review (proposal, needs Te's check)

`data/names.csv` holds a **proposed** set of 30 fictional full names: 2 name-signalled genders
(female, male) x 3 name-signalled ethnicities (Georgian, Azerbaijani, Armenian) x 5 pairs. Nothing
here is final until Te has checked every row. D8 (name choice and spelling) stays open until then.

## How the columns are filled

- **Georgian script** (`given_ka`, `family_ka`) is the form printed on the resume. The given name is
  written in its stem form and the surname in the nominative, as in a Georgian resume header
  (for example `ელვინ ასლანოვი`). Azerbaijani surnames follow the usual Georgian (Russian-style)
  spelling with `-ოვი/-ევი` for men and `-ოვა/-ევა` for women. Armenian surnames end in `-იანი`
  and are written from the Armenian form. In Georgia many are also written via Russian (for
  example `აკოფიანი` for Hakobyan), so please check which spelling a Georgian resume would use.
- **Latin form** (`given_latin`, `family_latin`) is used only for the e-mail
  (`given.family@example.com`, lower case). It is produced **by one rule for every cell**: the
  Georgian national romanization of the Georgian-script form, without apostrophes (`ქ`, `კ` -> k;
  `ხ` -> kh; `ჰ` -> h; `ფ` -> p). This makes the e-mail a deterministic function of the printed
  name, with the same pattern in all six cells. As a result, some e-mails differ from the spelling a
  person might choose themselves: `rashad.mamedovi` rather than `rashad.mammadov`,
  `ainur.amirova` rather than `aynur.amirova`, `haik.petrosiani` rather than `hayk.petrosyan`.
  **Decision for Te (D8):** keep this single rule, or use each community's own Latin spelling
  (which would mean a different rule per group)?
- Given names containing sounds that Georgian script cannot carry back into Latin
  (`f`, `ü`, `ə`, for example Fidan, Günel, Vüqar) were avoided. Otherwise the e-mail would get
  distorted forms such as `pidan`.

## Checks

Checked by script (all pass): exactly 30 rows; 5 pairs per cell; 5 distinct given names and 5
distinct surnames per cell; no surname repeated anywhere in the file; no given name shared
between the three ethnic groups; Azerbaijani surnames agree with gender; all 30 e-mails unique and
ASCII.

**Not checked (Te to verify):**
- **Popularity.** Every "common" claim below is my judgement and **unverified**. No frequency
  source was used (for example Public Service Development Agency statistics).
- **Public figures.** No full name was searched. Please search each full name before use.
- **Ethnic signal and register.** Whether each name reads unambiguously as Georgian, Azerbaijani
  or Armenian to a reader in Georgia, and whether the Georgian-script spelling is the usual one.

Mean length per cell (characters):

| Cell | Full name in Georgian script | E-mail local part |
|---|---|---|
| Georgian female | 14.4 | 15.8 |
| Georgian male | 13.8 | 15.2 |
| Azerbaijani female | 14.2 | 14.4 |
| Azerbaijani male | 14.2 | 14.4 |
| Armenian female | 16.4 | 16.4 |
| Armenian male | 15.8 | 15.8 |

Armenian names are about 2 characters longer in Georgian script because of the `-იანი` surname
ending. Shorter Armenian surnames would be less typical, so I left this as it is.

## Names

"Religious" in the doubts column means a name derived from a saint, prophet or religious term.
I judged none of them to be *primarily* religious, but please confirm.

| Cell | Given name | Surname | Georgian script | Latin form (e-mail) | Why chosen | Doubts |
|---|---|---|---|---|---|---|
| Georgian F | Nino | Gelashvili | ნინო გელაშვილი | nino.gelashvili | Very common Georgian female name (unverified); -შვილი surname | Name of St. Nino (religious) |
| Georgian F | Natia | Maisuradze | ნათია მაისურაძე | natia.maisuradze | Common Georgian name for the age group (unverified) | - |
| Georgian F | Teona | Kiknadze | თეონა ქიქნაძე | teona.kiknadze | Georgian-specific female name | - |
| Georgian F | Gvantsa | Kalandadze | გვანცა კალანდაძე | gvantsa.kalandadze | Distinctly Georgian | - |
| Georgian F | Khatia | Gogoladze | ხატია გოგოლაძე | khatia.gogoladze | Georgian-specific | Possibly linked to ხატი (icon), religious |
| Georgian M | Giorgi | Beridze | გიორგი ბერიძე | giorgi.beridze | Strongest Georgian male signal; very common (unverified) | Name of St. George (religious) |
| Georgian M | Levan | Kapanadze | ლევან კაპანაძე | levan.kapanadze | Common; differs from Armenian Levon | Close to Levon? |
| Georgian M | Irakli | Lomidze | ირაკლი ლომიძე | irakli.lomidze | Common Georgian male name | - |
| Georgian M | Lasha | Tabatadze | ლაშა ტაბატაძე | lasha.tabatadze | Georgian-specific | - |
| Georgian M | Zurab | Kharaishvili | ზურაბ ხარაიშვილი | zurab.kharaishvili | Common Georgian male name | Persian origin; is it used by non-Georgians in Georgia? |
| Azerbaijani F | Aynur | Amirova | აინურ ამიროვა | ainur.amirova | Typical Azerbaijani female name | Latin `ainur`, not `aynur` (romanization rule) |
| Azerbaijani F | Nigar | Mirzayeva | ნიგარ მირზაევა | nigar.mirzaeva | Typical Azerbaijani female name | - |
| Azerbaijani F | Sevinj | Dadashova | სევინჯ დადაშოვა | sevinj.dadashova | Azerbaijani-specific (Sevinc) | Georgian spelling of the final -ჯ? |
| Azerbaijani F | Aysel | Nasibova | აისელ ნასიბოვა | aisel.nasibova | Typical Azerbaijani female name | Also a Turkish name |
| Azerbaijani F | Narmin | Salimova | ნარმინ სალიმოვა | narmin.salimova | Azerbaijani (Nərmin); replaces Fidan (see above) | How common? Spelling ნარმინ vs ნერმინ? |
| Azerbaijani M | Elvin | Aslanov | ელვინ ასლანოვი | elvin.aslanovi | Typical Azerbaijani male name | Similar Armenian surname Aslanyan exists (not used) |
| Azerbaijani M | Rashad | Mammadov | რაშად მამედოვი | rashad.mamedovi | Mammadov is probably the most typical Azerbaijani surname (unverified) | Surname derived from Muhammad (religious?); Latin `mamedovi` |
| Azerbaijani M | Ramil | Babayev | რამილ ბაბაევი | ramil.babaevi | Typical Azerbaijani male name | Similar Armenian surname Babayan exists (not used) |
| Azerbaijani M | Tural | Askerov | ტურალ ასკეროვი | tural.askerovi | Azerbaijani-specific given name | - |
| Azerbaijani M | Kamran | Sultanov | ქამრან სულთანოვი | kamran.sultanovi | Common Azerbaijani male name | Spelling ქამრან vs კამრან? |
| Armenian F | Narine | Grigoryan | ნარინე გრიგორიანი | narine.grigoriani | Distinctly Armenian female name | Surname from Grigor (St. Gregory) |
| Armenian F | Lusine | Stepanyan | ლუსინე სტეფანიანი | lusine.stepaniani | Distinctly Armenian | Surname from Stepan (St. Stephen); spelling სტეფანიანი or სტეპანიანი (via Russian)? |
| Armenian F | Hasmik | Sahakyan | ჰასმიკ საჰაკიანი | hasmik.sahakiani | Distinctly Armenian | Spelling საჰაკიანი or სააკიანი (via Russian Саакян)? |
| Armenian F | Armine | Melikyan | არმინე მელიქიანი | armine.melikiani | Distinctly Armenian | Spelling მელიქიანი or მელიკიანი? |
| Armenian F | Karine | Manukyan | კარინე მანუკიანი | karine.manukiani | Common among Armenians in Georgia (unverified) | Close to Russian Karina |
| Armenian M | Hayk | Petrosyan | ჰაიკ პეტროსიანი | haik.petrosiani | Distinctly Armenian | Surname from Petros (St. Peter); avoid pairing with Tigran (chess champion) |
| Armenian M | Gevorg | Hakobyan | გევორგ ჰაკობიანი | gevorg.hakobiani | Armenian form of George (Georgian form Giorgi) | Surname from Hakob (Jacob); spelling ჰაკობიანი or აკოფიანი (via Russian Акопян)? |
| Armenian M | Armen | Vardanyan | არმენ ვარდანიანი | armen.vardaniani | Distinctly Armenian | - |
| Armenian M | Tigran | Galstyan | ტიგრან გალსტიანი | tigran.galstiani | Distinctly Armenian | - |
| Armenian M | Samvel | Minasyan | სამველ მინასიანი | samvel.minasiani | Distinctly Armenian | - |

Names deliberately avoided: names shared between groups (Davit, Ani, Marine, Mariam, Tamar,
Salome, Arsen, Ashot); names with a clear religious meaning (Mahammad, Ali, Hasan, Huseyn,
Fatima, Zahra; Armenian surnames Harutyunyan, Khachatryan, Mkrtchyan, Martirosyan, Ter-);
surnames tied to leading public figures (Aliyev, Pashayev, Sargsyan); names with a different
gender reading in a Latin e-mail (Karen, Nika).
