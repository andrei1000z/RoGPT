"""Verificări fără GPU: extragerea rezultatelor și testele de cod."""
import re
import subprocess
import sys

CODE_TASKS = [
    ("suma_pare(lista) care întoarce suma numerelor pare din listă",
     "assert suma_pare([1,2,3,4]) == 6\nassert suma_pare([]) == 0"),
    ("este_palindrom(s) care ignoră spațiile și majusculele",
     "assert este_palindrom('Ana')\nassert este_palindrom('a b A')\nassert not este_palindrom('abc')"),
    ("al_doilea_maxim(lista) care întoarce a doua cea mai mare valoare distinctă",
     "assert al_doilea_maxim([1,3,5,5]) == 3\nassert al_doilea_maxim([9,2]) == 2"),
    ("numara_vocale(s) pentru vocalele românești a, ă, â, e, i, î, o, u, fără să conteze majusculele",
     "assert numara_vocale('Învățare') == 4\nassert numara_vocale('xyz') == 0"),
    ("fibonacci(n), cu fibonacci(0) == 0 și fibonacci(1) == 1",
     "assert fibonacci(0) == 0\nassert fibonacci(10) == 55"),
    ("inverseaza_cuvinte(s) care întoarce cuvintele în ordine inversă",
     "assert inverseaza_cuvinte('ana are mere') == 'mere are ana'"),
    ("este_prim(n)",
     "assert este_prim(2) and este_prim(97)\nassert not este_prim(1) and not este_prim(100)"),
    ("interclasare(a, b) care unește două liste sortate într-una sortată",
     "assert interclasare([1,4],[2,3,9]) == [1,2,3,4,9]\nassert interclasare([],[1]) == [1]"),
    ("frecventa(s) care întoarce un dicționar cu numărul de apariții ale fiecărui caracter",
     "assert frecventa('aab') == {'a': 2, 'b': 1}"),
    ("paranteze_corecte(s) pentru parantezele (), [] și {}",
     "assert paranteze_corecte('([{}])')\nassert not paranteze_corecte('(]')\nassert not paranteze_corecte('((')"),
]


def number(text):
    """Ultimul număr din răspuns, în notație românească sau englezească."""
    found = re.findall(r"-?\d+(?:[.,  ]\d{3})*(?:[.,]\d+)?", text)
    if not found:
        return None
    s = re.sub(r"[.,  ](?=\d{3}(?!\d))", "", found[-1]).replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def code_passes(answer, tests):
    block = re.search(r"```(?:python)?\s*\n(.*?)```", answer, re.S)
    source = (block.group(1) if block else answer) + "\n" + tests
    try:
        return subprocess.run([sys.executable, "-I", "-c", source], timeout=10, capture_output=True).returncode == 0
    except subprocess.TimeoutExpired:
        return False
