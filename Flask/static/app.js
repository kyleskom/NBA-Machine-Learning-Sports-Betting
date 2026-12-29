"use strict";

function revealCards() {
    if (!("IntersectionObserver" in window)) return;
    const observer = new IntersectionObserver((entries) => {
        for (const entry of entries) {
            if (entry.isIntersecting) {
                entry.target.classList.remove("is-pending");
                observer.unobserve(entry.target);
            }
        }
    }, { threshold: 0.15 });

    for (const element of document.querySelectorAll(".reveal")) {
        element.classList.add("is-pending");
        if (element.hasAttribute("data-delay")) {
            element.style.setProperty("--delay", element.dataset.delay + "ms");
        }
        observer.observe(element);
    }
}

async function loadDetails(url, signal) {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error("Unable to load data");
    const data = await response.json();
    if (!data.success) throw new Error(data.error || "Unable to load data");
    return data;
}

function setHeadshot(image, url, name) {
    const fallback = "https://cdn.nba.com/headshots/nba/latest/1040x760/fallback.png";
    image.alt = name || "";
    image.onerror = () => {
        image.onerror = null;
        image.src = fallback;
    };
    image.src = /^https?:\/\//i.test(url) ? url : fallback;
    image.hidden = false;
}

function setInjury(chip, description) {
    chip.className = "status-chip " + (description ? "status-injured" : "status-healthy");
    chip.textContent = description || "Healthy";
}

const profile = document.getElementById("player-modal");

function showProfile(teamModal, playerId) {
    teamModal.addEventListener("hidden.bs.modal", () => {
        document.getElementById("player-modal-id").textContent = playerId;
        bootstrap.Modal.getOrCreateInstance(profile).show();
    }, { once: true });
    bootstrap.Modal.getInstance(teamModal).hide();
}

function playerCard(player, teamModal) {
    const card = document.getElementById("player-card").content.cloneNode(true);
    const button = card.querySelector("button");
    if (player.playerId == null) button.disabled = true;
    button.addEventListener("click", () => showProfile(teamModal, player.playerId));
    setHeadshot(card.querySelector("img"), player.headshot, player.name);
    card.querySelector(".player-name").textContent = player.name || "N/A";
    card.querySelector(".number").textContent = "#" + (player.jerseyNum ?? "N/A");
    card.querySelector(".position").textContent = player.position || "N/A";
    card.querySelector(".player-meta").textContent =
        `Height: ${player.height || "N/A"} / Weight: ${player.weight || "N/A"}`;
    setInjury(card.querySelector(".status-chip"), player.injury === "Healthy" ? "" : "Injured");
    return card;
}

function bindRoster(modal) {
    const list = modal.querySelector(".player-list");
    const spinner = modal.querySelector(".loading-spinner");
    const error = modal.querySelector(".error-message");
    let loading = false;

    modal.addEventListener("shown.bs.modal", async () => {
        // A successful roster stays in its own modal for the lifetime of the page.
        if (loading || !list.hidden) return;
        loading = true;
        spinner.hidden = false;
        error.hidden = true;
        try {
            const { players } = await loadDetails("/team-data/" + encodeURIComponent(modal.dataset.team));
            players.sort((a, b) => (a.name || "").localeCompare(b.name || ""));
            const row = document.createElement("div");
            row.className = "row";
            row.append(...players.map(player => playerCard(player, modal)));
            list.replaceChildren(row);
            list.hidden = false;
        } catch (e) {
            error.textContent = e.message;
            error.hidden = false;
        } finally {
            spinner.hidden = true;
            loading = false;
        }
    });
}

function displayPlayer(player) {
    setHeadshot(document.getElementById("player-headshot"), player.headshot, player.name);
    document.getElementById("player-name").textContent = player.name || "N/A";
    const details = document.getElementById("player-details");
    for (const value of ["#" + (player.number ?? "N/A"), player.position, player.team]) {
        const tag = document.createElement("span");
        tag.className = "tag";
        tag.textContent = value || "N/A";
        details.append(tag);
    }
    const injury = player.injury;
    const description = injury?.designation
        ? [injury.designation, injury.description].filter(Boolean).join(" - ")
        : "";
    const chip = document.createElement("span");
    setInjury(chip, description);
    document.getElementById("player-injury").replaceChildren(chip);
}

function displayGames(games) {
    if (!games.length) throw new Error("No game data available");
    const body = document.getElementById("stats-body");
    for (const game of games) {
        const id = String(game.gameID);
        const date = `${id.slice(4, 6)}/${id.slice(6, 8)}/${id.slice(2, 4)}`;
        const cells = [date, game.mins, game.pts, game.reb, game.ast, game.stl,
            game.blk, game.TOV, game.fgp == null ? "--" : game.fgp + "%"];
        const row = body.insertRow();
        for (const value of cells) row.insertCell().textContent = value ?? "--";
    }
    document.getElementById("stats-table").hidden = false;
}

function bindProfile(modal) {
    const loading = document.getElementById("stats-loading");
    const error = document.getElementById("stats-error");
    let request;

    modal.addEventListener("shown.bs.modal", async () => {
        const playerId = document.getElementById("player-modal-id").textContent;
        request = new AbortController();
        const { signal } = request;
        try {
            const data = await loadDetails("/player-stats/" + encodeURIComponent(playerId), signal);
            if (signal.aborted) return;
            displayPlayer(data.player);
            displayGames(data.games);
        } catch (e) {
            if (signal.aborted) return;
            error.textContent = e.message;
            error.hidden = false;
        } finally {
            if (!signal.aborted) loading.hidden = true;
        }
    });

    modal.addEventListener("hidden.bs.modal", () => {
        request?.abort();
        loading.hidden = false;
        error.hidden = true;
        document.getElementById("stats-table").hidden = true;
        document.getElementById("player-headshot").hidden = true;
        for (const id of ["player-name", "player-details", "player-injury", "stats-body"]) {
            document.getElementById(id).replaceChildren();
        }
    });
}

revealCards();
document.querySelectorAll(".modal[data-team]").forEach(bindRoster);
bindProfile(profile);
