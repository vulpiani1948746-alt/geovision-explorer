# Come usare questi risultati nella relazione e nelle slide

Tutti i numeri sono della **zona 1 (sviluppo)**. Il 9 su 10 appartiene solo al sistema congelato su Piazza Bologna: non mettere i due numeri nella stessa tabella.

## I 10 casi di errore in una tabella (sera, 299 immagini, salvo indicazione)

| Caso | Frequenza | Quanto è certo |
|---|---|---|
| 1. Giusto fuori dai primi 5 (CLIP+DINOv2) | 13 (4,3%); fuori dai candidati del sistema: 2 | misurato |
| 2. Nei primi 5 ma non primo | 32 (10,7%); di giorno 60 su 400 | misurato |
| 3. Insegna leggibile, non trovata da EasyOCR | 3 su 59 | a occhio, campione |
| 4. Trovata ma letta male | 30 su 59 | a occhio, campione |
| – Illeggibile o non inquadrata | 14 + 8 su 59 | a occhio, campione |
| 5. Parola giusta letta, riordino sbagliato | formula del paper 6 su 64; parole approssimate 2 su 64 | misurato |
| 6. Il testo rovina il visivo | formula del paper 5; parole approssimate 2 (giorno: 26 e 5) | misurato |
| 7. Il testo corregge il visivo | formula del paper 1; parole approssimate 4 (giorno: 27 e 51) | misurato |
| 8. L'open-set rifiuta un locale scelto bene | 88 (29,4%), con 0 nomi sbagliati | misurato |
| 9. Riconosciuto ma non annunciato | 1 passaggio su 35 | misurato |
| 10. Assente da database e OpenStreetMap | 1 passaggio su 35; 13 su 25 se il locale è tolto dal database | misurato |

## Relazione
- **Capitolo "Analisi degli errori"**: la tabella sopra, le figure 1 e 2, i quattro passaggi mancati.
- **Capitolo "Confronto con TextInPlace"**: tabella di fedeltà (notebook 11, sezione 5), figura 3, prova fattoriale. Scrivere "riordino ispirato a TextInPlace".
- **Capitolo "Verifica geometrica"**: SIFT contro ORB, figura 4, tabella dei tempi. Dire "nessuna differenza dimostrata", non "sono uguali".
- **Lavori futuri**: metric learning, con la tabella dei dati indipendenti come motivo.
- **Da correggere**: il notebook 07 dice che di sera EasyOCR "non trova" le insegne. Vale per la zona 2; nella zona 1 le trova e le legge male.

## Slide (una frase ciascuna)
1. *Dove si perde il nome* – figura 1: "il sistema preferisce tacere: 29% di scelte giuste rifiutate, zero nomi sbagliati".
2. *Quando il testo aiuta* – figura 3: "la formula del paper, pensata per i numeri di stanza, in strada si fa ingannare da prezzi e civici".
3. *Esempio* – caso 6 (Bonellino: letto "bonelinn", perde per un "1" in comune). Prima di proiettarlo, sfocare volti e targhe.
4. *SIFT contro ORB* – figura 4: "stessa qualità entro l'incertezza, ORB circa 3 volte più veloce".

## Domande probabili
- **Perché ORB usa Hamming?** Il descrittore è fatto di 256 bit: si contano quelli diversi. L2 ha senso tra numeri reali.
- **Perché di sera SIFT e ORB crollano se i punti sono ancora 2000?** I punti ci sono, ma stanno su luci e riflessi che di giorno non esistono: poche coppie sono coerenti con un'unica omografia.
- **Perché non abbassate la soglia dell'open-set?** La sceglieremmo sui dati che usiamo per misurare: il risultato sarebbe gonfiato.
- **Perché la formula divide per |T_query|?** Dà un valore tra 0 e 1: la quota di scritte della query ritrovate nel riferimento. Difetto: con una sola scritta, una coincidenza vale 1.
