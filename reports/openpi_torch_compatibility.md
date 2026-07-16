# OpenPI torch compatibility patch

RLinf OpenPI revision `c5dc4b9296a1a4739bf52828f28a579f12dce763`
pins `torch==2.7.1`. This conflicts with the project's mandatory Blackwell
baseline (`torch==2.8.0+cu128`). The local editable checkout changes only the
dependency declaration to `torch>=2.8.0,<2.9.0`; no OpenPI runtime code is
modified. CUDA kernels and policy inference are revalidated after install.
