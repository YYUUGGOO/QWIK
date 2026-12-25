# Notices

QWIK is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version. It comes
with no warranty. See [LICENSE](LICENSE).

## Earlier MIT-licensed code

QWIK was released under the MIT License up to and including commit `920d21f`.
Code from those versions keeps its copyright and permission notice, which is in
[LICENSES/MIT.txt](LICENSES/MIT.txt).

## KH Coder

Parts of QWIK are derived from KH Coder, a program by Koichi Higuchi
(樋口耕一).

- Copyright (C) 2001- 樋口耕一 (Koichi Higuchi)
- Source: https://github.com/ko-ichi-h/khcoder (commit `7b7fbc1ae3b3b59c524189fbcbb1c616cb6ef006`)
- Licence: GNU General Public License, version 2 or any later version. QWIK uses
  it under version 3 or later.

The derived files were translated from Perl to Python and modified for QWIK in
2026. Each one says so in its header:

- `src/qwik/coding.py`, from `kh_lib/kh_cod.pm`, `kh_lib/kh_cod/a_code.pm`,
  `kh_lib/kh_cod/func.pm`, `kh_lib/mysql_a_word.pm` and
  `kh_lib/kh_cod/a_code/atom/*.pm`
- `src/qwik/khwords.py`, from `kh_lib/mysql_crossout.pm` (`get_default_freq`) and
  `kh_lib/gui_widget/hinshi.pm` (default POS selection)
- `src/qwik/khmorph.py`, from `kh_lib/mysql_ready.pm` (`hyosobun`: the units of
  the co-occurrence network, from the sentence, paragraph and heading rules) and
  the reading of KH Coder's word-splitting file (`config/khcN/khcN_ch.txt`)
- `src/qwik/khnet.py`, from `kh_lib/plotR/network.pm` (`r_plot_cmd_p4`),
  `kh_lib/gui_window/word_netgraph.pm` and `kh_lib/gui_widget/r_net.pm`. Its
  community, centrality and layout steps reimplement the behaviour of igraph
  0.7.0 (GPL-2 or later), the version KH Coder ships.
- `src/qwik/khlabels.py`, from `kh_lib/plotR/network.pm` and
  `network.txt` (the `wordlayout` step, which KH Coder takes from the
  `wordcloud` R package, and its `is_overlap` test).
- `src/qwik/khdraw.py`, from the drawing code of `kh_lib/plotR/network.pm`
  (ggplot2 2.1.0 sizes, colours and legends), the `labeling::extended` break
  algorithm of Talbot, Lin and Hanrahan, and the HCL colour conversion of R's
  `grDevices`. The Meiryo UI advance widths used for label sizes come from the
  font itself, Microsoft Meiryo UI, and are not copied from KH Coder.

QWIK is an independent project. It is not affiliated with or endorsed by the
author of KH Coder.

## PyMuPDF

QWIK uses PyMuPDF, which is available under the GNU Affero General Public
License version 3 or a commercial licence from Artifex. Anyone distributing QWIK
together with PyMuPDF must also follow PyMuPDF's licence for that part.
