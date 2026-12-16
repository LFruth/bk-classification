# Kev rank-then-verify evaluation (flat over all base classes)

- Eval file: `data/registry_eval.csv`
- Method: one choice question ranks all base classes, the top-10 are verified with noul questions (threshold 0.5)
- Rows: 388 | Kev server: `http://kev:8008`

## Metrics

| Metric | Value |
|---|---:|
| P@1 (primary) | 0.515 |
| P@2 (primary) | 0.629 |
| primary hit@5 | 0.755 |
| primary hit@10 | 0.879 |
| precision@5 | 0.169 |
| precision@10 | 0.099 |
| recall@5 | 0.750 |
| recall@10 | 0.879 |
| MRR | 0.650 |
| micro-F1 | 0.301 |
| macro-F1 | 0.175 |
| macro-F1 (present) | 0.323 |
| micro precision | 0.189 |
| macro precision | 0.139 |
| micro recall | 0.744 |
| macro recall | 0.342 |
| jaccard (samples) | 0.201 |
| jaccard (macro) | 0.126 |
| hamming loss | 0.105 |
| exact match | 0.003 |

## Per-class (support / precision / recall / F1)

| key | label | support | precision | recall | F1 |
|---|---|---:|---:|---:|---:|
| `01.00` | 01.00 Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `02.00` | 02.00 Wissenschaft und Kultur allgemein: Allgemeines | 5 | 0.011 | 0.800 | 0.023 |
| `05.00` | 05.00 Kommunikationswissenschaft: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `06.00` | 06.00 Information und Dokumentation: Allgemeines | 1 | 0.000 | 0.000 | 0.000 |
| `08.00` | 08.00 Philosophie: Allgemeines | 25 | 0.333 | 0.960 | 0.495 |
| `10.00` | 10.00 Geisteswissenschaften allgemein: Allgemeines | 2 | 0.005 | 1.000 | 0.010 |
| `11.00` | 11.00 Theologie, Religionswissenschaft: Allgemeines | 38 | 0.418 | 0.868 | 0.564 |
| `15.00` | 15.00 Geschichte: Allgemeines | 181 | 0.600 | 0.945 | 0.734 |
| `17.00` | 17.00 Sprach- und Literaturwissenschaft: Allgemeines | 27 | 0.188 | 0.778 | 0.302 |
| `18.00` | 18.00 Einzelne Sprachen und Literaturen allgemein | 33 | 0.263 | 0.939 | 0.411 |
| `20.00` | 20.00 Kunstwissenschaften: Allgemeines | 89 | 0.245 | 0.135 | 0.174 |
| `21.00` | 21.00 Malerei: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `24.00` | 24.00 Theater, Film, Musik: Allgemeines | 15 | 0.500 | 1.000 | 0.667 |
| `30.00` | 30.00 Naturwissenschaften allgemein: Allgemeines | 2 | 0.200 | 0.500 | 0.286 |
| `31.00` | 31.00 Mathematik: Allgemeines | 1 | 0.000 | 0.000 | 0.000 |
| `33.00` | 33.00 Physik: Allgemeines | 1 | 1.000 | 1.000 | 1.000 |
| `38.00` | 38.00 Geowissenschaften: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `39.00` | 39.00 Astronomie: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `42.00` | 42.00 Biologie: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `44.00` | 44.00 Medizin: Allgemeines | 2 | 0.500 | 0.500 | 0.500 |
| `49.00` | 49.00 Hauswirtschaft: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `54.00` | 54.00 Informatik: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `55.00` | 55.00 Technik der Verkehrsmittel, Verkehrswesen: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `56.00` | 56.00 Bauwesen: Allgemeines | 2 | 0.167 | 0.500 | 0.250 |
| `70.00` | 70.00 Sozialwissenschaften allgemein: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `71.00` | 71.00 Soziologie: Allgemeines | 1 | 0.200 | 1.000 | 0.333 |
| `73.00` | 73.00 Ethnologie: Allgemeines | 1 | 0.000 | 0.000 | 0.000 |
| `74.00` | 74.00 Geographie, Anthropogeographie: Allgemeines | 2 | 0.000 | 0.000 | 0.000 |
| `76.00` | 76.00 Sport, Freizeit, Erholung: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `79.00` | 79.00 Sozialpädagogik, Sozialarbeit: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `80.00` | 80.00 Pädagogik: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `81.00` | 81.00 Bildungswesen: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `83.00` | 83.00 Volkswirtschaft: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `85.00` | 85.00 Betriebswirtschaft: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `86.00` | 86.00 Recht: Allgemeines | 7 | 0.417 | 0.714 | 0.526 |
| `88.00` | 88.00 Verwaltungslehre, Verwaltungswissenschaft: Allgemeines | 0 | 0.000 | 0.000 | 0.000 |
| `89.00` | 89.00 Politologie: Allgemeines | 2 | 0.105 | 1.000 | 0.190 |

## Per-row predictions

| id | title | truth | predicted | top suggestion | hit |
|---|---|---|---|---|---|
| `69d51a1f6123d41bc36b5981` | Sammlung Schweizerischer Rechtsquellen | 86.00, 15.00 | 02.00, 10.00, 15.00, 86.00 | 86.00 | yes |
| `68ecc4d187bcc401b91042e3` | Quellensammlung zur Geschichte der deutschen Sozialpolitik 1867 bis 1914 | 15.00 | 10.00, 15.00, 70.00, 71.00, 79.00, 89.00 | 15.00 | yes |
| `6a8d61a3ad061761f9985a49` | Goethes Lyrik. Digitale Edition – Prototyp | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b646e` | Digitale Edition Duisburg, Sternbuschweg (Feld 37a) | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64fa` | Digitale Edition Willebadessen | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d66602e` | Das Geschichtswerk des Otto Morena und seiner Fortsetzer über die Taten Friedrichs I. in der Lomb... | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `6889eda2c5670106b96885f3` | The Geese Book | 24.00 | 02.00, 10.00, 11.00, 15.00, 20.00, 21.00, 24.00 | 10.00 | no |
| `69e7c5646123d41bc36b64ef` | Digitale Edition Grimlinghausen | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `686cda7fdfe34a43998c5f6e` | Guillelmus Autissiodorensis, Summa de officiis ecclesiasticis. Kritisch-digitale Erstausgabe | 11.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `69e7c5646123d41bc36b64b2` | Digitale Edition Gangelt | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666046` | Die Kölner Weltchronik 1273/88-1376 | 20.00 | 02.00, 10.00, 15.00 | 15.00 | no |
| `68ecb46787bcc401b91042b8` | Edition der Briefe Philipp Jakob Speners (1635–1705) vor allem aus der Berliner Zeit (1691–1705) | 11.00 | 02.00, 10.00, 11.00, 15.00 | 11.00 | yes |
| `68c1367bc5670106b9689926` | Bernd Alois Zimmermann-Gesamtausgabe. Historisch-kritische Ausgabe seiner Werke, Schriften und Br... | 24.00 | 02.00, 10.00, 20.00, 24.00 | 24.00 | yes |
| `69e7c5646123d41bc36b64de` | Digitale Edition Tholey | 15.00 | 02.00, 06.00, 10.00, 15.00 | 02.00 | no |
| `6870edd983f2c314d79ffdd2` | Edition der naturwissenschaftlichen Schriften Lichtenbergs | 33.00 | 02.00, 30.00, 33.00 | 33.00 | yes |
| `691c851be9824341eed054b6` | PAVES-e | 18.00, 15.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69d5143e6123d41bc36b5972` | Lexicon of Greek Personal Names | 15.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `691b337ee9824341eed0534d` | Historical Dictionary of Canon Law in Hispanic America and the Philippines | 11.00, 86.00 | 10.00, 11.00, 15.00, 86.00 | 86.00 | no |
| `681a0babdb0dfd74bb485ba3` | Schriften und Nachlaß (Bd. 4, T. 1): Geschichte der Kunst des Alterthums: Text; Erste Auflage Dre... | 15.00 | 02.00, 10.00, 15.00, 20.00, 21.00 | 20.00 | no |
| `686fa77883f2c314d79ffcf8` | Durandi de Sancto Porciano Scriptum super IV Libros Sententiarum. Distinctiones 39-44 Libri Secun... | 11.00, 08.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `68c42422c5670106b9689b11` | Patristik: Dionysius Areopagita | 11.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `69e7c5646123d41bc36b64b9` | Digitale Edition Höxter, Gartenstraße | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `681a0bfcdb0dfd74bb485bcc` | Schriften und Nachlaß (Bd. 10): Winckelmanns verstreute Handschriften: Materialien - Entwürfe - N... | 15.00 | 02.00, 10.00, 20.00, 21.00 | 20.00 | no |
| `693819b0e9824341eed063a1` | Flacius Briefwechsel. Digital | 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00 | 11.00 | yes |
| `6a6c7c18ad061761f99849da` | The Book of the Tales of Canterbury | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `68628eb2dfe34a43998c58d7` | Edition der Urkunden Ludwigs des Frommen | 20.00, 15.00 | 02.00, 10.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d666092` | Vita Bennonis II. episcopi Osnabrugensis auctore Nortberto abbate Iburgensi | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69d51b566123d41bc36b5988` | Die internationale Geschäftskorrespondenz von L. Kniffler & Co. (1859-1876) | 86.00 | 02.00, 10.00, 15.00, 85.00 | 10.00 | no |
| `6996df86ae7145677d666051` | Gunther der Dichter, Ligurinus | 20.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 18.00, 20.00, 24.00 | 17.00 | no |
| `68908200c5670106b96887fd` | Die Akten und Urkunden des Klosters und der Hofmeisterei Königsfelden (1308-1658) | 15.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666123` | Arnulf von Mailand, Liber gestorum recentium | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d6660cb` | Lantbert von Deutz, Vita Heribert. Miracula Heriberti. Gedichte. Liturgische Texte | 20.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b6447` | Digitale Edition Daseburg | 15.00 | 02.00, 10.00, 15.00, 20.00, 73.00 | 15.00 | yes |
| `68b6ae61c5670106b96895ca` | Inscriptiones Graecae | 15.00 | 02.00, 08.00, 10.00, 15.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b648f` | Digitale Edition Ansbach | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d666128` | Sigebert von Gembloux, Liber decennalis | 20.00 | 02.00, 10.00, 11.00, 15.00 | 10.00 | no |
| `69381d12e9824341eed06403` | Otto von Passau: Die 24 Alten digital | 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b650b` | Digitale Edition Hildesheim, Jüdischer Friedhof Teichstraße | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `68ecbc3487bcc401b91042c1` | Papsturkunden des frühen und hohen Mittelalters | 11.00 | 02.00, 10.00, 11.00, 15.00, 70.00 | 15.00 | no |
| `69e7c5646123d41bc36b6457` | Digitale Edition Bleicherode | 15.00 | 02.00, 06.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `68c165d9c5670106b96899d2` | Leibniz-Edition | 30.00 | 02.00, 08.00, 10.00, 15.00 | 10.00 | no |
| `69e7c5646123d41bc36b6415` | Digitale Edition Frankfurt am Main-Heddernheim | 15.00 | 01.00, 02.00, 10.00, 15.00, 74.00 | 15.00 | yes |
| `691b15cce9824341eed05323` | Corpus Grammaticorum Latinorum | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `6889f177c5670106b96885f8` | Euripides Scholia | 15.00 | 10.00, 17.00, 18.00 | 17.00 | no |
| `6874f69483f2c314d7a00064` | Soemmering-Ausgabe | 30.00, 44.00 | 02.00, 10.00, 15.00, 30.00, 42.00, 44.00 | 02.00 | no |
| `69e7c5646123d41bc36b6464` | Digitale Edition Krakow, ReMO | 15.00 | 02.00, 06.00, 10.00, 17.00, 18.00, 24.00 | 02.00 | no |
| `6996df86ae7145677d666135` | Salviani presbyteri Massiliensis Libri qui supersunt | 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 11.00 | no |
| `6996df86ae7145677d66603f` | Die Werke Wipos | 20.00 | 02.00, 05.00, 06.00, 10.00, 17.00, 18.00, 20.00, 24.00, 54.00, 70.00 | 17.00 | no |
| `69e7c5646123d41bc36b64b8` | Digitale Edition Ingelheim-Großwinternheim | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `68c40feec5670106b9689ae9` | Prosopographia Imperii Romani | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `68a339b8c5670106b9688ee0` | Felsbilder und Inschriften am Karakorum Highway | 11.00, 15.00 | 02.00, 10.00, 15.00, 20.00, 73.00 | 10.00 | no |
| `6890aec8c5670106b968880e` | Karl-Jaspers-Gesamtausgabe | 08.00, 44.00 | 02.00, 08.00, 10.00 | 08.00 | yes |
| `6870ed4383f2c314d79ffdc7` | Namenforschung | 17.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 38.00, 74.00 | 10.00 | no |
| `691b15fce9824341eed05324` | Siege of Antioch Project | 18.00 | 10.00, 15.00 | 15.00 | no |
| `6891bf2fc5670106b96888ac` | The James Joyce Digital Archive: Ulysses & Finnegans Wake | 17.00, 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | yes |
| `68c41a18c5670106b9689afe` | Martin Bucers Deutsche Schriften | 11.00 | 02.00, 10.00, 11.00, 15.00 | 11.00 | yes |
| `68ecd37587bcc401b910430e` | Kolb-Proust Archive for Research | 17.00 | 02.00, 08.00, 10.00, 17.00, 18.00, 20.00 | 17.00 | yes |
| `6996df86ae7145677d6660d1` | Passiones vitaeque sanctorum aevi Merovingici (II) | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b6512` | Digitale Edition Dresden, alter Friedhof, Pulsnitzer Straße | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666083` | Gai Solii Apollinaris Sidonii Epistulae et carmina [Anhang: Fausti aliorumque epistulae ad Rurici... | 20.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 10.00 | no |
| `691c75a6e9824341eed05483` | Hans Christian Andersen's Fairy Tales and Stories. Translated by John Irons | 18.00, 20.00 | 02.00, 10.00, 17.00, 18.00, 76.00 | 18.00 | yes |
| `6996df86ae7145677d6660de` | Reginonis abbatis Prumiensis Chronicon cum continuatione Treverensi | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69244bb7e9824341eed058c5` | Wilhelm von Humboldt: Schriften | 17.00, 02.00 | 02.00, 08.00, 10.00, 17.00, 18.00, 80.00, 81.00 | 17.00 | yes |
| `68c4284ac5670106b9689b15` | Forschungsportal BACH | 24.00 | 02.00, 06.00, 10.00, 15.00, 20.00, 24.00 | 24.00 | yes |
| `69d515e46123d41bc36b597c` | Neolatina Sarmatica | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `6996df86ae7145677d6660b1` | Annales Bertiniani | 20.00 | 02.00, 10.00, 15.00, 89.00 | 15.00 | no |
| `6996df86ae7145677d666126` | Politische Schriften des Lupold von Bebenburg | 20.00 | 08.00, 10.00, 15.00, 70.00, 89.00 | 10.00 | no |
| `687e02b12bc2275d9f66ba0f` | Herausgabe der Acta Pacis Westphalicae | 15.00 | 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b63fc` | Digitale Edition Mönchengladbach-Wickrath | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `69381d26e9824341eed06409` | Philipp Hainhofer. Das große Stammbuch | 20.00 | 02.00, 10.00, 15.00, 17.00, 20.00 | 10.00 | no |
| `691b14b1e9824341eed0531c` | Briefverkehr der Stadt St. Gallen 1400-1650 | 17.00 | 02.00, 10.00, 15.00 | 15.00 | no |
| `67d3fecafa618e15d5143546` | Alexander von Humboldt-Forschung | 20.00 | 02.00, 10.00, 15.00 | 02.00 | no |
| `6b04ba3906f2760c8a56bdb4` | Historie von Simon zu Trient – Digitale Edition | 15.00, 17.00, 18.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6456` | Digitale Edition Bommersheim | 15.00 | 02.00, 10.00, 15.00, 20.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d6660e4` | Passiones vitaeque sanctorum aevi Merovingici et antiquiorum aliquot (I) | 20.00 | 02.00, 10.00, 11.00, 15.00 | 10.00 | no |
| `69e7c5646123d41bc36b6482` | Digitale Edition Hausberge | 15.00 | 02.00, 10.00, 15.00 | 02.00 | no |
| `68ecc74687bcc401b9104306` | Das Corpus der hethitischen Festrituale | 15.00 | 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b64b0` | Digitale Edition Willich-Anrath | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `6996df86ae7145677d666099` | Iohannis abbatis Victoriensis Liber certarum historiarum. Teil 1 | 20.00 | 02.00, 10.00, 11.00, 15.00, 18.00 | 15.00 | no |
| `6895e7c8c5670106b9688b62` | Die Inschriften des ptolemäerzeitlichen Tempels von Edfu | 11.00 | 10.00, 15.00 | 10.00 | no |
| `686b9dd1dfe34a43998c5ee7` | Sammlung, Kommentierung und Herausgabe von Papyrusurkunden | 06.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `6996df86ae7145677d666089` | Hrotsvithae Opera | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 24.00 | 17.00 | no |
| `69e7c5646123d41bc36b6407` | Digitale Edition Venlo, (alter Friedhof) Broekhofpad | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `69380ebfe9824341eed0625a` | Zwischen Theologie, frühmoderner Naturwissenschaft und politischer Korrespondenz: Die sozinianisc... | 08.00 | 02.00, 08.00, 10.00, 11.00, 15.00 | 10.00 | no |
| `69e7c5646123d41bc36b64c8` | Digitale Edition Höxter-Bruchhausen | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `68ece32d87bcc401b9104316` | Deutsche Texte des Mittelalters | 15.00, 18.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b643e` | Digitale Edition Rüthen-Oestereiden | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64a8` | Digitale Edition Altena | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6507` | Digitale Edition Geilenkirchen | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `689d9fc2c5670106b9688d72` | Durandi de Sancto Porciano Scriptum super IV libros Sententiarum Buch I, Prolog und dd. 1-3 | 11.00, 08.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `6996df86ae7145677d666045` | Pauli Historia Romana | 20.00 | 02.00, 10.00, 15.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b64db` | Digitale Edition Ahaus | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `68ecbd5c87bcc401b91042c5` | Orlando di Lasso-Gesamtausgabe | 24.00 | 02.00, 10.00, 24.00 | 24.00 | yes |
| `69e7c5646123d41bc36b6428` | Digitale Edition Bonn, Bad-Godesberg, (neuer Friedhof) | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666158` | Bayerische Chroniken des 14. Jahrhunderts | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b6434` | Digitale Edition Bingen | 15.00 | 02.00, 10.00, 15.00 | 10.00 | no |
| `68ecb84487bcc401b91042be` | Theologenbriefwechsel im Südwesten des Reichs in der Frühen Neuzeit (1550-1620) | 11.00, 17.00 | 02.00, 08.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `68ecc1b187bcc401b91042d0` | Digitale Gesamtedition und Übersetzung des koptisch-sahidischen Alten Testamentes | 11.00, 15.00 | 02.00, 10.00, 11.00, 17.00, 18.00 | 11.00 | yes |
| `686e22ccdfe34a43998c6031` | Die Formierung Europas durch Überwindung der Spaltung im 12. Jahrhundert | 15.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | yes |
| `68ecb42887bcc401b91042b7` | Edition dreier zentraler Kommentare zu den Sentenzen des Petrus Lombardus | 11.00 | 02.00, 08.00, 10.00, 11.00 | 11.00 | yes |
| `6938148fe9824341eed062ce` | Early Modern German Texts | 18.00 | 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b643b` | Digitale Edition Issum | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666084` | Die Briefe Heinrichs IV. | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `681a0c13db0dfd74bb485bd3` | Schriften und Nachlaß (Bd. 7,2, T. 2): Description des pierres gravées du feu Baron de Stosch: Fl... | 15.00 | 02.00, 10.00, 20.00 | 20.00 | no |
| `6996df86ae7145677d66611c` | Libelli de lite imperatorum et pontificum | 20.00 | 02.00, 10.00, 11.00, 15.00, 86.00, 89.00 | 15.00 | no |
| `68a337e3c5670106b9688edd` | Hethitische Forschungen | 15.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `6afd816406f2760c8a56ba1e` | Anton Ulrich Herzog zu Braunschweig-Lüneburg | 20.00 | 02.00, 08.00, 10.00, 17.00, 18.00, 24.00 | 17.00 | no |
| `69e7c5646123d41bc36b648e` | Digitale Edition Bad Münstereifel-Arloff | 15.00 | 01.00, 02.00, 10.00, 15.00 | 02.00 | no |
| `6996df86ae7145677d666156` | Libelli de lite imperatorum et pontificum | 20.00 | 02.00, 10.00, 11.00, 15.00, 86.00, 89.00 | 15.00 | no |
| `6996df86ae7145677d666022` | Gregorii Turonensis Opera. Teil 2: Miracula et opera minora | 20.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `6874f8c783f2c314d7a0009b` | Internationale Voltaire-Ausgabe | 08.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 08.00 | yes |
| `69e7c5646123d41bc36b64ec` | Digitale Edition Neuss | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `691b1550e9824341eed0531f` | Lea - kriittinen editio | 18.00, 17.00 | 02.00, 05.00, 10.00, 17.00, 18.00, 20.00, 24.00 | 17.00 | no |
| `69e7c5646123d41bc36b645a` | Digitale Edition Jüchen-Hochneukirch | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6400` | Digitale Edition Dortmund-Aplerbeck, Schweizer Allee | 15.00 | 02.00, 10.00, 15.00 | 02.00 | no |
| `69e7c5646123d41bc36b641b` | Digitale Edition Brüggen-Bracht | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b649b` | Digitale Edition Dormagen | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6420` | Digitale Edition Schlüsselburg | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `693818dde9824341eed0638b` | edition humboldt digital | 17.00 | 02.00, 10.00, 15.00, 30.00, 38.00, 42.00, 74.00 | 02.00 | no |
| `6889d4a1c5670106b96885bc` | OPERA - Spektrum des europäischen Musiktheaters in Einzeleditionen | 24.00 | 02.00, 10.00, 17.00, 20.00, 24.00 | 24.00 | yes |
| `69e7c5646123d41bc36b64d4` | Digitale Edition Brilon-Alme | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6472` | Digitale Edition Herford | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69d50f486123d41bc36b5955` | EarlyPrint | 17.00, 18.00 | 02.00, 06.00, 10.00, 17.00, 18.00, 54.00 | 17.00 | yes |
| `6996df86ae7145677d66615c` | Der Wolfenbütteler „Rapularius“ | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 86.00 | 10.00 | no |
| `69380afae9824341eed06232` | Arthur Schnitzler: Digital Critical Editions. Works from 1905–1931 | 17.00, 18.00 | 02.00, 10.00, 17.00, 18.00, 24.00 | 17.00 | yes |
| `69e7c5646123d41bc36b6423` | Digitale Edition Wallerstein | 15.00 | 02.00, 10.00, 15.00 | 10.00 | no |
| `69e7c5646123d41bc36b6484` | Digitale Edition Siegburg | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d66614a` | Ottokars Österreichische Reimchronik. Teil 1 | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69381325e9824341eed06292` | Adlige und bäuerliche Lebenswelten in den Akten ostpreußischer Gutsarchive | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `691b156fe9824341eed05320` | Electronic Edition of the works of Jean-Joseph Rabearivelo | 17.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | yes |
| `68c13a34c5670106b968994f` | Regesta Imperii | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d66607d` | Die Weltchronik des Mönchs Albert 1273/77-1454/56 | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `68c165dac5670106b96899d4` | Gottfried Wilhelm Leibniz: Naturwissenschaftlich- medizinisch-technische Schriften – Reihe VIII d... | 08.00 | 02.00, 08.00, 10.00, 30.00, 44.00 | 30.00 | no |
| `6891e651c5670106b96889ae` | Ernst Troeltsch-Gesamtausgabe | 08.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 70.00, 71.00 | 08.00 | yes |
| `68907a01c5670106b96887f8` | Heinrich Wölfflin - Gesammelte Werke | 20.00 | 02.00, 10.00, 20.00, 21.00 | 20.00 | yes |
| `6996df86ae7145677d666077` | Magni Felicis Ennodi Opera | 20.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `68ecc55e87bcc401b9104301` | Formulae - Litterae - Chartae | 15.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 86.00 | 15.00 | yes |
| `6822f935db0dfd74bb4862ed` | Die DDR im Blick der Stasi. Die geheimen Berichte an die SED-Führung | 15.00 | 02.00, 10.00, 15.00, 70.00, 89.00 | 15.00 | yes |
| `68c41f29c5670106b9689b0e` | Corpus der Quellen zur Geschichte der Juden im spätmittelalterlichen Reich | 20.00, 15.00 | 10.00, 15.00 | 15.00 | no |
| `681a0b97db0dfd74bb485b9a` | Schriften und Nachlaß (Bd. 2, T. 3): Briefe, Entwürfe und Rezensionen zu den herkulanischen Schri... | 15.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 20.00 | 10.00 | no |
| `67d96eb6fa618e15d51436a1` | Die alexandrinische und antiochenische Bibelexegese in der Spätantike | 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b649e` | Digitale Edition Mönchengladbach-Odenkirchen | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d66605d` | Fl. Merobaudis reliquiae. Blossii Aemilii Dracontii Carmina. Eugenii Toletani episcopi Carmina et... | 20.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b6474` | Digitale Edition Rheineck-Bad Breisig, Alter Friedhof | 15.00 | 02.00, 10.00, 15.00, 20.00, 56.00 | 10.00 | no |
| `69e7c5646123d41bc36b64b4` | Digitale Edition Steinheim | 15.00 | 02.00, 10.00, 15.00, 20.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64cd` | Digitale Edition Eschweiler-Weisweiler (Alter Teil) | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `684c0b1bdfe34a43998c4a93` | Durandi de Sancto Porciano Scriptum super IV Libros Sententiarum. Distinctiones 43-50 Libri Quarti | 11.00, 08.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `691b1d2de9824341eed05331` | Digital Mishnah Project | 11.00 | 02.00, 06.00, 08.00, 10.00, 11.00, 54.00 | 11.00 | yes |
| `69e7c5646123d41bc36b6443` | Digitale Edition Linnich | 15.00 | 02.00, 10.00, 15.00, 20.00 | 15.00 | yes |
| `693814c0e9824341eed062e0` | Digital Edition of Fernando Pessoa. Projects and Publications | 18.00 | 02.00, 06.00, 08.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `691b166ee9824341eed05327` | Register of Older Slovenian Manuscripts | 18.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b6480` | Digitale Edition Frankfurt am Main, Battonnstraße | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `681a0bc0db0dfd74bb485bac` | Schriften und Nachlaß (Bd. 4, T. 3): Geschichte der Kunst des Alterthums: allgemeiner Kommentar :... | 15.00 | 02.00, 10.00, 15.00, 20.00, 21.00 | 20.00 | no |
| `692476f4e9824341eed059d6` | Online-Edition der Protokolle der Fraktionen des Deutschen Bundestags | 89.00 | 02.00, 10.00, 15.00, 70.00, 89.00 | 89.00 | yes |
| `69381d78e9824341eed06416` | Portal des deutschen Briefes im 18. Jahrhundert | 18.00 | 02.00, 05.00, 10.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b6493` | Digitale Edition Borken (Westfalen), Am Replingsfunder | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `68ed071e87bcc401b9104340` | Johannes Brahms. Neue Ausgabe sämtlicher Werke | 24.00 | 02.00, 10.00, 24.00 | 24.00 | yes |
| `6893623bc5670106b9688a7a` | Wieland | 18.00 | 02.00, 08.00, 10.00, 17.00, 18.00, 20.00 | 17.00 | no |
| `69e7c5646123d41bc36b64f6` | Digitale Edition Brilon | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b647a` | Digitale Edition Krefeld (alter Friedhof) | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69d51b166123d41bc36b5986` | The International Business Correspondence of L. Kniffler & Co. (1859-1876) | 86.00 | 02.00, 10.00, 15.00, 83.00, 85.00 | 85.00 | no |
| `69e7c5646123d41bc36b6438` | Digitale Edition Schopfloch | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6506` | Digitale Edition Grevenbroich-Hemmerden | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `6996df86ae7145677d666132` | Die Chronik des Bischofs Thietmar von Merseburg und ihre Korveier Überarbeitung | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b64cf` | Digitale Edition Aschersleben, Schmidtmannstr. 35 | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6496` | Digitale Edition Hamburg-Altona, Königstraße (Hamburger Teil) | 15.00 | 02.00, 10.00, 15.00, 20.00, 56.00 | 02.00 | no |
| `686bb22fdfe34a43998c5f06` | Novum Testamentum Graecum: Editio Critica Maior | 11.00 | 02.00, 10.00, 11.00, 17.00, 18.00 | 11.00 | yes |
| `68ecb7ae87bcc401b91042bc` | Edition der Briefe Robert und Clara Schumanns mit Freunden und Künstlerkollegen | 24.00, 17.00 | 02.00, 10.00, 24.00 | 24.00 | yes |
| `69e7c5646123d41bc36b640b` | Digitale Edition Dortmund-Dorstfeld | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d6660f3` | Q. Aurelii Symmachi quae supersunt | 20.00 | 02.00, 10.00, 15.00 | 10.00 | no |
| `68626f1bdfe34a43998c5720` | Herausgabe der gesammelten Werke G.W.F. Hegels | 08.00 | 02.00, 08.00, 10.00 | 08.00 | yes |
| `6a6c7931ad061761f99849aa` | The Book of the Tales of Canterbury - The general Prologue | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b643d` | Digitale Edition Krefeld (neuer Friedhof) | 15.00 | 02.00, 06.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d6660ea` | Lamperti monachi Hersfeldensis Opera [Anhang: Annales Weissenburgenses | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b6488` | Digitale Edition Sittard | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `6835ba1bdfe34a43998c364c` | Forschungsdaten Hans Vaihinger | 08.00 | 02.00, 06.00, 08.00, 10.00 | 08.00 | yes |
| `69e7c5646123d41bc36b6418` | Digitale Edition Grevenbroich-Wevelinghoven | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69382032e9824341eed06435` | Digitale Edition Weilerswist-Lommersum | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6938138be9824341eed062b4` | Werke Otto von Bismarcks – digital | 15.00 | 02.00, 06.00, 10.00, 15.00, 70.00, 89.00 | 15.00 | yes |
| `6996df86ae7145677d666131` | Deutsche Kaiserchronik | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 17.00 | no |
| `6996df86ae7145677d666161` | Die Kreuzfahrt des Landgrafen Ludwigs des Frommen von Thüringen | 20.00 | 02.00, 10.00, 15.00, 55.00, 76.00 | 15.00 | no |
| `689d9fc2c5670106b9688d70` | Durandi de Sancto Porciano Scriptum super IV Libros Sententiarum. Distinctiones 26-42 Libri Quarti | 11.00, 08.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `6996df86ae7145677d6660f7` | Iohannis abbatis Victoriensis Liber certarum historiarum. Teil 2 | 20.00 | 02.00, 10.00, 11.00, 15.00, 18.00 | 15.00 | no |
| `691c75c7e9824341eed05484` | Historisch-philologischer Kommentar zur Chronik des Johannes Malalas | 11.00 | 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b64ca` | Digitale Edition Miesenheim | 15.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 20.00 | 15.00 | yes |
| `689341e8c5670106b9688a6c` | Kirchenlied-Edition | 11.00, 24.00 | 02.00, 10.00, 11.00, 24.00 | 24.00 | no |
| `69d5164b6123d41bc36b597d` | Nürnberger Briefbücher | 15.00 | 02.00, 05.00, 10.00, 15.00, 17.00, 18.00, 70.00 | 15.00 | yes |
| `69e7c5646123d41bc36b642e` | Digitale Edition Drmoul (Dürrmaul) | 15.00 | 02.00, 10.00, 17.00, 18.00, 20.00 | 02.00 | no |
| `69e7c5646123d41bc36b6510` | Digitale Edition Duisburg, Sternbuschweg (Feld 22) | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64a3` | Digitale Edition Haigerloch | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69381aafe9824341eed063c4` | Hans Kelsen Werke | 86.00 | 08.00, 10.00, 70.00, 86.00 | 86.00 | yes |
| `69e7c5646123d41bc36b6500` | Digitale Edition Würselen-Morsbach | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `688a0e7fc5670106b9688630` | Robert Schumann's Poetic World (RSPW): Drama - Oratorio - Vocal Symphony - Literary Work: an hist... | 24.00 | 02.00, 10.00, 20.00, 24.00 | 24.00 | yes |
| `69381309e9824341eed0628b` | Schleiermacher – Kritische Gesamtausgabe | 11.00 | 02.00, 08.00, 10.00, 11.00, 17.00, 18.00 | 08.00 | no |
| `69d50e836123d41bc36b5954` | Digitales Dossier Alexander von Humboldt und Kuba (1800–1830) | 15.00, 17.00 | 02.00, 10.00, 15.00, 74.00 | 15.00 | yes |
| `6889f36bc5670106b96885fa` | Parzival-Projekt | 17.00 | 02.00, 06.00, 08.00, 10.00, 17.00, 18.00 | 17.00 | yes |
| `689d9fc2c5670106b9688d6a` | Durandi de Sancto Porciano Scriptum super IV libros Sententiarum Buch I, dd. 36-48 | 11.00, 08.00 | 08.00, 11.00 | 11.00 | yes |
| `69e7c5646123d41bc36b6409` | Digitale Edition Memmelsdorf / Unterfranken | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69d519b46123d41bc36b5980` | Tabula Salomonis | 11.00 | 02.00, 10.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b6461` | Digitale Edition Jüchen-Garzweiler | 15.00 | 02.00, 06.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `68ecce7087bcc401b910430b` | Münchener Texte und Untersuchungen zur deutschen Literatur des Mittelalters | 15.00 | 10.00, 17.00, 18.00 | 17.00 | no |
| `69380b59e9824341eed06237` | Arthur Schnitzler - Digitale historisch-kritische Edition (Werke 1905 bis 1931) | 18.00 | 02.00, 10.00, 17.00, 18.00, 24.00 | 17.00 | no |
| `69e7c5646123d41bc36b644b` | Digitale Edition Brilon-Madfeld | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69381341e9824341eed062a5` | Commentaria in Aristotelem Graeca et Byzantina | 08.00 | 08.00, 10.00, 81.00 | 08.00 | yes |
| `69e7c5646123d41bc36b648b` | Digitale Edition Brüggen, Hochstraße | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `688b6b0ac5670106b968868c` | Nietzsche-Kommentar | 08.00 | 02.00, 08.00, 10.00 | 08.00 | yes |
| `69e7c5646123d41bc36b64d7` | Digitale Edition Illingen | 15.00 | 02.00, 06.00, 10.00, 15.00 | 02.00 | no |
| `6996df86ae7145677d666088` | Ratpert, St. Galler Klostergeschichten | 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `6890b500c5670106b9688813` | Marx-Engels-Gesamtausgabe | 08.00 | 02.00, 08.00, 10.00, 15.00, 70.00, 71.00 | 70.00 | no |
| `6996df86ae7145677d66607e` | Die Werke Liudprands von Cremona | 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b64c0` | Digitale Edition Höxter, Corbiestraße (Alter Friedhof) | 15.00 | 02.00, 10.00, 15.00, 20.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64bd` | Digitale Edition Höxter-Fürstenau | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6485` | Digitale Edition Plettenberg | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64ac` | Digitale Edition Saarbrücken, alt | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 02.00 | no |
| `6980afc21a2e4531597bd604` | Hannah Arendt. Kritische Gesamtausgabe | 08.00 | 02.00, 08.00, 10.00, 18.00, 70.00, 89.00 | 08.00 | yes |
| `69e7c5646123d41bc36b6431` | Digitale Edition Hennef | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `6989dfc81a2e4531597bda72` | The Memoirs of Sherlock Holmes | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `6a16e44e5cfe6070fd121eda` | Marx-Engels-Gesamtausgabe | 15.00 | 02.00, 08.00, 10.00, 70.00, 71.00 | 08.00 | no |
| `69e7c5646123d41bc36b6469` | Digitale Edition Erfurt, Cyriakstraße | 15.00 | 02.00, 10.00, 15.00, 20.00, 56.00, 73.00 | 15.00 | yes |
| `6980af821a2e4531597bd5e3` | Synoptische Edition des kabbalistischen Traktats Keter Shem Ṭov | 02.00 | 08.00, 10.00, 11.00 | 11.00 | no |
| `6996df86ae7145677d66613a` | Cassiodori Senatoris Variae | 20.00 | 02.00, 10.00, 15.00, 18.00 | 10.00 | no |
| `6996df86ae7145677d666038` | Die Lebensbeschreibungen der Königin Mathilde | 20.00 | 02.00, 10.00, 15.00, 89.00 | 15.00 | no |
| `69e7c5646123d41bc36b646d` | Digitale Edition Bad Driburg - Dringenberg | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `693815f8e9824341eed06303` | Burchards Dekret Digital | 11.00, 20.00 | 02.00, 10.00, 11.00, 15.00, 86.00 | 86.00 | no |
| `69d51be46123d41bc36b598b` | TravLab | 17.00 | 02.00, 06.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `6996df86ae7145677d66604a` | Quellen zur böhmischen Inquisition im 14. Jahrhundert | 20.00 | 10.00, 11.00, 15.00 | 15.00 | no |
| `6afd843906f2760c8a56ba3f` | Athanasius Kircher an Herzog August den Jüngeren. Lateinische Briefe der Jahre 1650-1666 | 20.00, 11.00, 08.00 | 02.00, 06.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `691b1a37e9824341eed0532f` | The DYBBUK project | 17.00, 20.00 | 02.00, 10.00, 17.00, 18.00, 20.00, 24.00 | 17.00 | yes |
| `67f8de45db0dfd74bb484c25` | Wirkungsgeschichte von Goethes Werk „Zur Farbenlehre“ in Berlin 1810-1832 | 18.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 20.00 | 10.00 | no |
| `6889e9ddc5670106b96885ea` | When the Wall Came Down. The Perception of German Reunification in International Diplomatic Docum... | 15.00 | 10.00, 15.00, 70.00, 89.00 | 15.00 | yes |
| `688b697dc5670106b968868a` | Der späte Nietzsche | 08.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 08.00 | yes |
| `68874fd9c5670106b96884f9` | Die Kasseler Ausgabe der Werke und Briefwechsel der Brüder Grimm: Briefwechsel der Brüder Grimm m... | 17.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | yes |
| `693816cfe9824341eed0630c` | Commentaria in Aristotelem Graeca et Byzantina | 08.00 | 02.00, 08.00, 10.00, 18.00 | 08.00 | yes |
| `69d511ab6123d41bc36b5967` | Foreign Relations of the United States (FRUS) | 74.00, 89.00 | 15.00, 70.00, 89.00 | 15.00 | no |
| `69e7c5646123d41bc36b6466` | Digitale Edition Saarlouis | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 02.00 | no |
| `69381e0ce9824341eed0642e` | The Schedula diversarum artium – a digital critical Edition | 20.00 | 02.00, 10.00, 15.00, 20.00 | 10.00 | no |
| `68c41d6ec5670106b9689b09` | Melanchthon-Briefwechsel | 11.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b6499` | Digitale Edition Uelzen | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69381335e9824341eed0629b` | Anpassungsstrategien der späten mitteleuropäischen Monarchie am preußischen Beispiel 1786 bis 1918 | 20.00 | 02.00, 10.00, 15.00, 70.00, 89.00 | 15.00 | no |
| `69e7c5646123d41bc36b64d2` | Digitale Edition Schwanenberg-Lentholt | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69d8c1e66123d41bc36b5b14` | Die Korrespondenz der Constance de Salm (1767-1845) | 15.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b6509` | Digitale Edition Königswinter | 15.00 | 02.00, 10.00, 15.00, 56.00 | 15.00 | yes |
| `6996df86ae7145677d66613c` | Adam von Bremen, Hamburgische Kirchengeschichte | 20.00 | 02.00, 08.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d666143` | Laurentius monachus Casinensis archiepiscopus Amalfitanus, Opera | 20.00 | 02.00, 10.00, 11.00 | 11.00 | no |
| `6909c768e9824341eed04c9e` | Ernst Haeckel (1834-1919): Online-Briefedition | 02.00 | 02.00, 10.00, 42.00 | 02.00 | yes |
| `69e7c5646123d41bc36b644e` | Digitale Edition Hamburg-Harburg | 15.00 | 01.00, 02.00, 06.00, 10.00, 15.00, 74.00 | 15.00 | yes |
| `681a0bdcdb0dfd74bb485bb1` | Schriften und Nachlaß (Bd. 4, T. 4): Anmerkungen über die Geschichte der Kunst des Alterthums: Dr... | 15.00 | 02.00, 10.00, 15.00, 20.00, 21.00 | 20.00 | no |
| `69e7c5646123d41bc36b64e3` | Digitale Edition Dortmund-Wickede, Bockumweg | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6476` | Digitale Edition Mönchengladbach-Rheindahlen | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `69381c7de9824341eed063f5` | Johannes Serranus' Dictionarium Latinogermanicum | 17.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | yes |
| `68a33858c5670106b9688edf` | Starigard/Oldenburg - Wolin - Novgorod | 15.00, 17.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `682497a8db0dfd74bb486695` | Netzwerke der Nonnen. Edition und Erschließung der Briefsammlung aus Kloster Lüne (ca. 1460-1555) | 17.00, 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `691b22a6e9824341eed05332` | An Edition of the Welsh Merlin Poetry | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `6a34f175ad061761f9983261` | Johann Christoph und Luise Adelgunde Victorie Gottsched: Briefwechsel. Ein Korrespondenznetzwerk... | 10.00, 17.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 18.00 | 17.00 | no |
| `6996df86ae7145677d666055` | Historisch-politische Schriften des Dietrich von Nieheim. Teil 1: Viridarium imperatorum et regum... | 20.00 | 02.00, 10.00, 15.00, 89.00 | 15.00 | no |
| `69e7c5646123d41bc36b6427` | Digitale Edition Duisburg-Mattlerbusch | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d6660ed` | Jakob Unrest, Österreichische Chronik | 20.00 | 01.00, 02.00, 10.00, 15.00, 18.00, 70.00 | 15.00 | no |
| `69e7c5646123d41bc36b645e` | Digitale Edition Rüthen | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b641e` | Digitale Edition Mönchengladbach-Giesenkirchen | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6502` | Digitale Edition Schnaittach, Friedhof I | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64cc` | Digitale Edition Dortmund-Mengede | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64c5` | Digitale Edition Bayreuth | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `68ecbd3487bcc401b91042c4` | Ptolemaeus Arabus et Latinus (PAL) | 20.00 | 02.00, 10.00, 30.00, 31.00, 39.00 | 39.00 | no |
| `69e7c5646123d41bc36b6453` | Digitale Edition Titz-Rödingen | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `691b152fe9824341eed0531e` | Yö ja päivä – kriittinen editio | 18.00 | 02.00, 10.00, 17.00, 18.00, 20.00, 24.00 | 17.00 | no |
| `6996df86ae7145677d66610a` | Carmen de bello Saxonico [Anhang: Conquestio Heinrici IV. imperatoris] | 20.00 | 10.00, 15.00 | 15.00 | no |
| `67f8f103db0dfd74bb484dbe` | ARCHITRAVE - Kunst und Architektur in Paris und Versailles im Spiegel deutscher Reiseberichte des... | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00, 20.00 | 20.00 | yes |
| `69e7c5646123d41bc36b649c` | Digitale Edition Korschenbroich-Glehn | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d6660ad` | Monumenta Erphesfurtensia saec. XII. XIII. XIV. | 20.00 | 02.00, 10.00, 15.00, 20.00 | 15.00 | no |
| `68c40f55c5670106b9689ae8` | Edition der evangelischen Kirchenordnungen des 16. Jahrhunderts | 11.00 | 08.00, 10.00, 11.00, 15.00 | 11.00 | yes |
| `68ecb93487bcc401b91042bf` | Leipziger Ausgabe der Werke von Felix Mendelssohn Bartholdy | 24.00 | 02.00, 10.00, 24.00 | 24.00 | yes |
| `6996df86ae7145677d666145` | Victoris Vitensis Historia persecutionis Africanae provinciae sub Geiserico et Hunirico regibus W... | 20.00 | 10.00, 11.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d6660a9` | Annales Marbacenses qui dicuntur [Anhang: Annales Alsatici breviores] | 20.00 | 10.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d6660fc` | Venanti Honori Clementiani Fortunati presbyteri Italici Opera poetica | 20.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b640e` | Digitale Edition Dortmund-Lütgendortmund | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69380bcae9824341eed06241` | Korrespondenzen der Frühromantik. Edition – Annotation – Netzwerkforschung | 18.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b6437` | Digitale Edition Duisburg-Ruhrort | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69381723e9824341eed0632c` | The Austrian Bible Translator | 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b6451` | Digitale Edition Kempen | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `6895e7e3c5670106b9688b63` | L'Europe des Humanistes - Europa Humanistica | 15.00, 17.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 17.00 | no |
| `6a10111c5cfe6070fd121a39` | Kalīla and Dimna - Anonym Classic | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `68907cf8c5670106b96887fa` | GlossViBe | 02.00 | 02.00, 06.00, 10.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `68d1773ce6f3ec5c77201c19` | Kommentierung der Fragmente der griechischen Komödie | 17.00 | 02.00, 08.00, 10.00, 17.00, 18.00, 24.00 | 17.00 | yes |
| `69e7c5646123d41bc36b64c2` | Digitale Edition Nieheim | 15.00 | 02.00, 10.00, 15.00, 20.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64ea` | Digitale Edition Borken (Westfalen), Ortsteil Gemen | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `68a33a13c5670106b9688ee2` | Septuaginta-Unternehmen | 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 11.00 | yes |
| `68ecee4d87bcc401b910431f` | Bernd Alois Zimmermann-Gesamtausgabe | 24.00 | 02.00, 10.00, 20.00, 24.00 | 24.00 | yes |
| `689d9fcac5670106b9688d78` | Durandus - Texte der kritischen Edition | 11.00, 08.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `69e7c5646123d41bc36b64e4` | Digitale Edition Bonn, Bad-Godesberg, Mehlem | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b647d` | Digitale Edition Bad Bodenteich | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666060` | Gregorii Turonensis Opera. Teil 1: Libri historiarum X | 20.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b64af` | Digitale Edition Duisburg-Beeck | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d6660c1` | Die Prüfeninger Vita Bischof Ottos I. von Bamberg nach der Fassung des Großen Österreichischen Le... | 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00 | 15.00 | no |
| `6996df86ae7145677d66609a` | Sextus Amarcius, Sermones | 20.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69381df9e9824341eed06426` | Rezeptionsorientierte Edition der Kirchenjahrespredigten Taulers | 20.00, 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b6491` | Digitale Edition Oberhausen-Lirich | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6450` | Digitale Edition Heilbronn | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69380a52e9824341eed06214` | Disiecta Membra - Stone Architecture and Urbanism in Roman Germany | 56.00, 20.00 | 02.00, 10.00, 15.00, 20.00, 56.00 | 10.00 | no |
| `6996df86ae7145677d666129` | Fredegarii et aliorum Chronica. Vitae sanctorum | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d666058` | Vitae sancti Bonifatii archiepiscopi Moguntini | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `6879e1ce89b04e34bbbdd0ec` | Hans Kelsen Werke. Band 9. Veröffentlichte Schriften 1921-1923 | 86.00 | 10.00, 70.00, 86.00, 89.00 | 86.00 | yes |
| `6996df86ae7145677d6660b5` | Otloh von St. Emmeram, Liber visionum | 20.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 18.00, 20.00 | 10.00 | no |
| `6996df86ae7145677d666037` | Arbeonis episcopi Frisingensis Vitae sanctorum Haimhrammi et Corbiniani | 20.00 | 02.00, 10.00, 11.00, 15.00, 18.00 | 11.00 | no |
| `69e7c5646123d41bc36b64da` | Digitale Edition Mülheim an der Ruhr | 15.00 | 01.00, 02.00, 06.00, 10.00, 15.00, 18.00 | 02.00 | no |
| `69e7c5646123d41bc36b64a5` | Digitale Edition St. Ingbert | 15.00 | 02.00, 06.00, 10.00, 15.00 | 02.00 | no |
| `6996df86ae7145677d666102` | Die Schriften des Alexander von Roes und des Engelbert von Admont. Teil 1: Alexander von Roes, Sc... | 20.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `6996df86ae7145677d66609f` | Historisch-politische Schriften des Dietrich von Nieheim. Teil 2: Historie de gestis Romanorum pr... | 20.00 | 10.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b64f5` | Digitale Edition St. Wendel | 15.00 | 02.00, 06.00, 10.00, 15.00, 73.00 | 02.00 | no |
| `6891e6d2c5670106b96889b2` | Stifter-Ausgabe | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `6996df86ae7145677d66610d` | Ruotgers Lebensbeschreibung des Erzbischofs Bruno von Köln | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `69e7c5646123d41bc36b6424` | Digitale Edition Brühl | 15.00 | 02.00, 10.00, 15.00, 20.00, 56.00 | 15.00 | yes |
| `688a0bf0c5670106b9688606` | Deutsche Reichstagsakten, Jüngere Reihe (1532-1555) | 15.00 | 10.00, 15.00, 70.00, 89.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6419` | Digitale Edition Bornheim-Hersel | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6875019483f2c314d7a00135` | Corpus Musicae Ottomanicae | 10.00 | 10.00, 24.00 | 24.00 | no |
| `69e7c5646123d41bc36b6515` | Digitale Edition Dortmund Hauptfriedhof | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6406` | Digitale Edition Gifhorn | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `68907c1fc5670106b96887f9` | Heinrich Bullinger-Briefwechseledition | 11.00, 15.00 | 02.00, 10.00, 11.00, 15.00, 17.00 | 15.00 | no |
| `6895e886c5670106b9688b65` | Forschungen zur antiken Sklaverei | 15.00 | 10.00, 15.00 | 15.00 | yes |
| `6996df86ae7145677d666106` | Die Annales Quedlinburgenses | 20.00 | 02.00, 10.00, 15.00 | 15.00 | no |
| `6989e0531a2e4531597bda74` | The Edinburgh Conan Doyle Project | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `6996df86ae7145677d666111` | Corippi Africani grammatici Libri qui supersunt | 20.00 | 08.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b64a9` | Digitale Edition Gonnesweiler | 15.00 | 02.00, 06.00, 10.00, 15.00 | 02.00 | no |
| `691c763ee9824341eed05499` | Buddhist Stone Sutras in China | 15.00, 17.00 | 02.00, 06.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 11.00 | no |
| `69d4fa5f6123d41bc36b5914` | Aleksis Kivi: Yö ja päivä (= Night and Day) – kriittinen editio | 18.00 | 02.00, 10.00, 17.00, 18.00, 24.00 | 17.00 | no |
| `69e7c5646123d41bc36b6441` | Digitale Edition Quedlinburg | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69381d4de9824341eed0640f` | Philipp Hainhofer: Reiseberichte & Sammlungsbeschreibungen 1594–1636: Edition und Datensammlung z... | 20.00 | 02.00, 10.00, 15.00, 20.00, 21.00 | 20.00 | yes |
| `688a0364c5670106b96885fc` | GlossViBe - Early Medieval Glosses And The Question Of Their Genesis A Case Study On The Vienna Bede | 15.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 17.00 | no |
| `6afd8cd506f2760c8a56ba45` | Briefe der Fruchtbringenden Gesellschaft und Beilagen. Die Zeit Fürst Ludwigs von Anhalt-Köthen 1... | 02.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b64e1` | Digitale Edition Ingelheim, Friedhof Rotweinstraße | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64f1` | Digitale Edition Venlo, (neuer Friedhof) Ganzenstraat | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `686e70b183f2c314d79ffc0e` | Niklas Luhmann - Theorie als Passion | 71.00 | 02.00, 08.00, 10.00, 70.00, 71.00 | 71.00 | yes |
| `6996df86ae7145677d66606e` | Annales regni Francorum inde a. 741 usque ad 829, qui dicuntur Annales Laurissenses maiores et Ei... | 20.00 | 10.00, 15.00 | 15.00 | no |
| `6819d71cdb0dfd74bb485b25` | Jean Paul – Sämtliche Briefe digital | 17.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 17.00 | yes |
| `69e7c5646123d41bc36b6432` | Digitale Edition Mönchengladbach | 15.00 | 02.00, 06.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `689d9fc2c5670106b9688d75` | Durandi de Sancto Porciano Scriptum super IV Libros Sententiarum. Distinctiones 20-25 Libri Quarti | 11.00, 08.00 | 08.00, 10.00, 11.00 | 11.00 | yes |
| `69e7c5646123d41bc36b64a1` | Digitale Edition Höxter-Ottbergen | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d66614c` | Die Chronik des Mathias von Neuenburg | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `6996df86ae7145677d6660bd` | Iotsald von Saint-Claude, Vita des Abtes Odilo von Cluny | 20.00 | 02.00, 10.00, 11.00, 15.00 | 15.00 | no |
| `6996df86ae7145677d6660ba` | Die Schriften des Alexander von Roes | 20.00 | 02.00, 08.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b646a` | Digitale Edition Beelitz | 15.00 | 02.00, 10.00, 11.00, 15.00 | 10.00 | no |
| `68c41addc5670106b9689b02` | Prehistoric Bronze Finds | 15.00 | 02.00, 10.00, 15.00, 20.00 | 15.00 | yes |
| `69381b4ae9824341eed063cc` | Herzog August der Jüngere von Braunschweig-Wolfenbüttel (1579-1666): Ephemerides. Sive Diarium (1... | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `68c40a37c5670106b9689ae1` | Census of Antique Works of Art and Architecture known in the Renaissance | 20.00, 56.00 | 02.00, 10.00, 15.00, 20.00 | 20.00 | yes |
| `6824d771db0dfd74bb4866a9` | Feuerbach-Gesamtausgabe | 08.00 | 02.00, 08.00, 10.00, 11.00 | 08.00 | yes |
| `688b6ca7c5670106b968868e` | Wittgenstein's Nachlass - The Bergen Electronic Edition (BEE) | 08.00 | 02.00, 08.00, 10.00, 17.00 | 08.00 | yes |
| `6989e0541a2e4531597bda75` | The Stark Munro Letters | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `68cac1ade6f3ec5c77201a6f` | Carl-Maria-von-Weber-Gesamtausgabe | 24.00 | 02.00, 10.00, 24.00 | 24.00 | yes |
| `68ecca1787bcc401b9104308` | Neue Bach-Ausgabe | 24.00 | 02.00, 10.00, 24.00 | 24.00 | yes |
| `69e7c5646123d41bc36b6445` | Digitale Edition Würzburg - Heidingsfeld | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `681a0bfbdb0dfd74bb485bc6` | Schriften und Nachlaß (Bd. 9, T. 1): Vermischte Schriften zur Kunst, Kunsttheorie und Geschichte:... | 15.00 | 02.00, 10.00, 15.00, 17.00, 20.00, 21.00 | 20.00 | no |
| `69e7c5646123d41bc36b6411` | Digitale Edition Dortmund-Hörde, Hörder Kampweg | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6989df9e1a2e4531597bda6f` | Memories and Adventures | 18.00 | 02.00, 10.00, 17.00, 18.00 | 17.00 | no |
| `68b6ae8bc5670106b96895cd` | Maximen / Philosophie | 08.00, 31.00 | 08.00, 10.00 | 08.00 | yes |
| `69d518b96123d41bc36b597f` | Zentrale Serien des Kantons Zürich (19. und 20. Jahrhundert) | 74.00, 86.00 | 02.00, 06.00, 86.00, 88.00 | 86.00 | no |
| `69e7c5646123d41bc36b6489` | Digitale Edition Meerbusch-Lank-Latum | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `6996df86ae7145677d6660d2` | Libelli de lite imperatorum et pontificum | 20.00 | 02.00, 10.00, 11.00, 15.00, 86.00, 89.00 | 15.00 | no |
| `69e7c5646123d41bc36b6402` | Digitale Edition Dresden, neuer Friedhof, Fiedlerstraße 3 | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `681a0b76db0dfd74bb485b8b` | Schriften und Nachlaß (Bd. 1): „Von der Restauration der Antiquen“: eine unvollendete Schrift Win... | 15.00 | 02.00, 10.00, 15.00, 20.00, 21.00 | 20.00 | no |
| `69e7c5646123d41bc36b640f` | Digitale Edition Geldern | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `693803b7e9824341eed06211` | Aloys Hirt: Briefwechsel und Amtliche Schriften | 15.00 | 02.00, 10.00, 15.00 | 10.00 | no |
| `6889f6a9c5670106b96885fb` | Die frühbuddhistischen Handschriften aus Gandhāra | 11.00, 17.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 10.00 | no |
| `69e7c5646123d41bc36b645c` | Digitale Edition Freudental, Alter Friedhof im Alleenfeld | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6460` | Digitale Edition Viersen-Süchteln | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `69d4f9256123d41bc36b5913` | Aleksis Kivi: Lea – kriittinen editio | 18.00 | 02.00, 10.00, 17.00, 18.00, 20.00, 24.00 | 17.00 | no |
| `6996df86ae7145677d6660e7` | Das Leben der Liutbirg | 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00, 24.00, 73.00 | 15.00 | no |
| `691b16cde9824341eed05329` | Monumenta Germaniae Historica | 15.00 | 02.00, 10.00, 15.00, 86.00, 89.00 | 15.00 | yes |
| `69e7c5646123d41bc36b64bb` | Digitale Edition Bad Münstereifel | 15.00 | 02.00, 06.00, 10.00 | 02.00 | no |
| `69e7c5646123d41bc36b650d` | Digitale Edition Grevenbroich-Hülchrath | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6478` | Digitale Edition Bornheim | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6891e69ec5670106b96889b0` | Wagner-Gesamtausgabe | 24.00 | 02.00, 10.00, 20.00, 24.00 | 24.00 | yes |
| `6996df86ae7145677d666032` | Die Sachsengeschichte des Widukind von Korvei [Anhang: Die Schrift über die Herkunft der Schwaben] | 20.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `6996df86ae7145677d66611b` | Benzo von Alba, Sieben Bücher an Kaiser Heinrich IV. | 20.00 | 02.00, 10.00, 15.00 | 15.00 | no |
| `6827255adb0dfd74bb48678a` | Das Rote Buch – Digitale Edition des ältesten Görlitzer Stadtbuchs 1305 – 1416 | 15.00 | 02.00, 10.00, 15.00, 17.00, 18.00 | 15.00 | yes |
| `6891bcb8c5670106b96888a8` | *La nature des dieux* Cicéron | 08.00, 11.00 | 02.00, 08.00, 10.00, 17.00, 18.00 | 08.00 | yes |
| `69e7c5646123d41bc36b64d5` | Digitale Edition Willich | 15.00 | 02.00, 10.00, 15.00, 70.00 | 15.00 | yes |
| `681a0c24db0dfd74bb485bde` | Schriften und Nachlaß (Bd. 6, T. 3): Monumenti antichi inediti spiegati ed illustrati: Materialien | 15.00 | 02.00, 10.00, 15.00, 20.00 | 10.00 | no |
| `6996df86ae7145677d6660a6` | Die Werke des Konrad von Megenberg, Ökonomik. Teil 1 | 20.00 | 02.00, 10.00, 18.00, 49.00, 70.00, 83.00, 85.00 | 83.00 | no |
| `69e7c5646123d41bc36b642c` | Digitale Edition Raesfeld | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `6996df86ae7145677d666112` | Vita Anskarii auctore Rimberto [Anhang: Vita Rimberti] | 20.00 | 02.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 15.00 | no |
| `69e7c5646123d41bc36b64fe` | Digitale Edition Lage | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `6a0c3e352840c83a7a4b92f3` | Kalila and Dimna Edition | 18.00 | 10.00, 17.00, 18.00 | 17.00 | no |
| `69e7c5646123d41bc36b6449` | Digitale Edition Darmstadt | 15.00 | 02.00, 10.00, 15.00 | 15.00 | yes |
| `69e7c5646123d41bc36b642a` | Digitale Edition Viersen | 15.00 | 02.00, 10.00, 15.00, 70.00, 73.00 | 15.00 | yes |
| `68c418d2c5670106b9689af2` | Geschichte der Südwestdeutschen Hofmusik im 18. Jahrhundert | 15.00, 24.00 | 02.00, 10.00, 15.00, 20.00, 24.00 | 24.00 | no |
| `69e7c5646123d41bc36b64e6` | Digitale Edition Petershagen | 15.00 | 02.00, 10.00, 15.00, 73.00 | 15.00 | yes |
| `69e7c5646123d41bc36b6514` | Digitale Edition Köln-Deutz | 15.00 | 02.00, 06.00, 10.00, 15.00 | 15.00 | yes |
| `68ecc03487bcc401b91042ce` | Diplomatische Dokumente der Schweiz | 73.00, 15.00 | 02.00, 10.00, 15.00, 70.00, 89.00 | 15.00 | no |
| `6938135de9824341eed062ae` | Ginza – Die „Heilige Schrift“ der Mandäer – Edition, Übersetzung und Kommentierung des Linken Gin... | 11.00 | 02.00, 08.00, 10.00, 11.00, 15.00, 17.00, 18.00 | 11.00 | yes |
