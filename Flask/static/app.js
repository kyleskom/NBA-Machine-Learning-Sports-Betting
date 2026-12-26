// Provider fields are untrusted. Populate text nodes and keep event handlers local.
const teamModal = document.getElementById("team-modal");
const playerModal = document.getElementById("player-modal");

function element(tag, className, value) {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = value ?? "";
    return node;
}

function renderDetails(parent, player) {
    const details = element("span", "tag-row");
    for (const text of [`#${player.number ?? "—"}`, player.position, player.team]) {
        if (text) details.append(element("span", "tag", text));
    }
    parent.replaceChildren(details, element("span", player.injuryStatus ? "status-chip status-injured" : "player-meta",
        player.injuryStatus || "Availability unknown"));
}

function playerCard(player) {
    const column = element("div", "col-12 col-xl-6 mb-3");
    const button = element("button", "player-card d-flex gap-3");
    if (player.headshot) {
        const photo = element("img", "player-headshot");
        photo.alt = "";
        photo.src = player.headshot;
        button.append(photo);
    }
    const details = element("span", "");
    renderDetails(details, player);
    details.prepend(element("span", "player-name d-block", player.name));
    button.append(details);
    column.append(button);
    button.disabled = !/^[0-9]{1,12}$/.test(player.playerId);
    button.addEventListener("click", () => {
        teamModal.addEventListener("hidden.bs.modal", () => {
            document.getElementById("player-modal-id").textContent = player.playerId;
            bootstrap.Modal.getOrCreateInstance(playerModal).show();
        }, { once: true });
        bootstrap.Modal.getInstance(teamModal).hide();
    });
    return column;
}

async function load(modal, path, spinner, error, render) {
    const controller = new AbortController();
    modal.addEventListener("hide.bs.modal", () => controller.abort(), { once: true });
    spinner.style.display = "block";
    error.style.display = "none";
    try {
        const response = await fetch(path, { signal: controller.signal });
        const data = await response.json();
        if (!response.ok || !data.success) throw new Error();
        if (!controller.signal.aborted) render(data);
    } catch {
        if (!controller.signal.aborted) {
            error.textContent = "Player data is unavailable.";
            error.style.display = "block";
        }
    } finally {
        if (!controller.signal.aborted) spinner.style.display = "none";
    }
}

teamModal.addEventListener("show.bs.modal", event => {
    const team = event.relatedTarget.dataset.team;
    document.getElementById("team-modal-label").textContent = `${team} roster`;
    const list = teamModal.querySelector(".player-list");
    list.style.display = "none";
    load(teamModal, `/team-data/${encodeURIComponent(team)}`,
        teamModal.querySelector(".loading-spinner"), teamModal.querySelector(".error-message"), data => {
            const row = element("div", "row");
            if (!data.players.length) row.textContent = "Roster unavailable.";
            data.players.sort((a, b) => String(a.name).localeCompare(String(b.name)));
            row.append(...data.players.map(playerCard));
            list.replaceChildren(row);
            list.style.display = "block";
        });
});

function gameRow(game) {
    const date = game.gameID.slice(0, 8);
    const row = element("tr", "");
    const values = [`${date.slice(0, 4)}-${date.slice(4, 6)}-${date.slice(6)}`,
        game.mins, game.pts, game.reb, game.ast, game.stl, game.blk, game.TOV, game.fgp];
    for (const value of values) row.append(element("td", "", value ?? "—"));
    return row;
}

playerModal.addEventListener("show.bs.modal", () => {
    const id = document.getElementById("player-modal-id").textContent;
    const name = document.getElementById("player-name");
    const details = document.getElementById("player-details");
    const photo = document.getElementById("player-headshot");
    const table = document.getElementById("stats-table");
    name.textContent = "";
    details.replaceChildren();
    photo.style.display = "none";
    table.style.display = "none";
    load(playerModal, `/player-stats/${encodeURIComponent(id)}`,
        document.getElementById("stats-loading"), document.getElementById("stats-error"), data => {
            name.textContent = data.player.name;
            if (data.player.headshot) {
                photo.src = data.player.headshot;
                photo.style.display = "block";
            }
            renderDetails(details, data.player);
            if (!data.games.length) {
                details.append(element("p", "player-meta", "No recent games available."));
                return;
            }
            document.getElementById("stats-body").replaceChildren(...data.games.map(gameRow));
            table.style.display = "block";
        });
});
