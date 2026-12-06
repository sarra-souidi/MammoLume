// Adresse du serveur d'analyse.
// Lancé avec start.bat (port 8000) : même adresse que le site -> "".
// Lancé avec "npx serve" (port 3000) : le modèle tourne sur le port 8000 de la même machine.
// Site hébergé ailleurs : remplacez par l'adresse HTTPS de l'API, par ex. "https://votrenom-mammolume.hf.space"
window.MAMMOLUME_API = (location.port === "3000") ? "http://" + location.hostname + ":8000" : "";
