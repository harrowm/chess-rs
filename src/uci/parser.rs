//! Pure whitespace-based parser for UCI input commands.

use crate::ChessError;
use crate::board::Position;

/// Parsed `go` search parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GoParams {
    pub depth: Option<u8>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u32>,
    pub infinite: bool,
    pub ponder: bool,
    pub perft: Option<u32>,
}

/// Parsed UCI command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UciCommand {
    Uci,
    IsReady,
    UciNewGame,
    SetOption {
        name: String,
        value: Option<String>,
    },
    Position {
        position: Position,
        moves: Vec<String>,
    },
    Go(GoParams),
    Stop,
    PonderHit,
    Quit,
    Display,
    Bench(Option<u8>),
    Empty,
}

/// Parses one line of UCI input.
pub fn parse_command(line: &str) -> Result<UciCommand, ChessError> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return Ok(UciCommand::Empty);
    }

    match tokens[0] {
        "uci" => Ok(UciCommand::Uci),
        "isready" => Ok(UciCommand::IsReady),
        "ucinewgame" => Ok(UciCommand::UciNewGame),
        "stop" => Ok(UciCommand::Stop),
        "ponderhit" => Ok(UciCommand::PonderHit),
        "quit" => Ok(UciCommand::Quit),
        "d" => Ok(UciCommand::Display),
        "bench" => {
            let depth =
                if let Some(tok) = tokens.get(1) {
                    Some(tok.parse::<u8>().map_err(|_| {
                        ChessError::InvalidUci(format!("invalid bench depth '{tok}'"))
                    })?)
                } else {
                    None
                };
            Ok(UciCommand::Bench(depth))
        }
        "setoption" => parse_setoption(&tokens[1..]),
        "position" => parse_position(&tokens[1..]),
        "go" => parse_go(&tokens[1..]),
        other => Err(ChessError::InvalidUci(format!("unknown command '{other}'"))),
    }
}

fn parse_setoption(tokens: &[&str]) -> Result<UciCommand, ChessError> {
    let name_pos = tokens
        .iter()
        .position(|&t| t == "name")
        .ok_or_else(|| ChessError::InvalidUci("setoption missing 'name'".into()))?;
    let rest = &tokens[name_pos + 1..];
    if let Some(val_pos) = rest.iter().position(|&t| t == "value") {
        let name = rest[..val_pos].join(" ");
        let value = rest[val_pos + 1..].join(" ");
        if name.is_empty() {
            return Err(ChessError::InvalidUci("empty option name".into()));
        }
        Ok(UciCommand::SetOption {
            name,
            value: Some(value),
        })
    } else {
        let name = rest.join(" ");
        if name.is_empty() {
            return Err(ChessError::InvalidUci("empty option name".into()));
        }
        Ok(UciCommand::SetOption { name, value: None })
    }
}

fn parse_position(tokens: &[&str]) -> Result<UciCommand, ChessError> {
    if tokens.is_empty() {
        return Err(ChessError::InvalidUci(
            "position missing startpos/fen".into(),
        ));
    }
    let moves_idx = tokens.iter().position(|&t| t == "moves");
    let pos_tokens = match moves_idx {
        Some(idx) => &tokens[..idx],
        None => tokens,
    };
    let moves = match moves_idx {
        Some(idx) => tokens[idx + 1..].iter().map(|s| (*s).to_string()).collect(),
        None => Vec::new(),
    };

    let position = match pos_tokens[0] {
        "startpos" => Position::startpos(),
        "fen" => {
            let fen = pos_tokens[1..].join(" ");
            Position::from_fen(&fen)?
        }
        other => {
            return Err(ChessError::InvalidUci(format!(
                "expected 'startpos' or 'fen', got '{other}'"
            )));
        }
    };

    Ok(UciCommand::Position { position, moves })
}

fn parse_go(tokens: &[&str]) -> Result<UciCommand, ChessError> {
    let mut params = GoParams::default();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "infinite" => {
                params.infinite = true;
                i += 1;
            }
            "ponder" => {
                params.ponder = true;
                i += 1;
            }
            "depth" => {
                params.depth = Some(parse_next_u8(tokens, &mut i, "depth")?);
            }
            "nodes" => {
                params.nodes = Some(parse_next_u64(tokens, &mut i, "nodes")?);
            }
            "movetime" => {
                params.movetime = Some(parse_next_u64(tokens, &mut i, "movetime")?);
            }
            "wtime" => {
                params.wtime = Some(parse_next_u64(tokens, &mut i, "wtime")?);
            }
            "btime" => {
                params.btime = Some(parse_next_u64(tokens, &mut i, "btime")?);
            }
            "winc" => {
                params.winc = Some(parse_next_u64(tokens, &mut i, "winc")?);
            }
            "binc" => {
                params.binc = Some(parse_next_u64(tokens, &mut i, "binc")?);
            }
            "movestogo" => {
                params.movestogo = Some(parse_next_u32(tokens, &mut i, "movestogo")?);
            }
            "perft" => {
                params.perft = Some(parse_next_u32(tokens, &mut i, "perft")?);
            }
            _ => {
                // Ignore unrecognized go sub-tokens for forward compatibility with GUIs.
                i += 1;
            }
        }
    }
    Ok(UciCommand::Go(params))
}

fn parse_next_u8(tokens: &[&str], idx: &mut usize, field: &str) -> Result<u8, ChessError> {
    let tok = tokens
        .get(*idx + 1)
        .ok_or_else(|| ChessError::InvalidUci(format!("go {field} missing value")))?;
    let val = tok
        .parse::<u8>()
        .map_err(|_| ChessError::InvalidUci(format!("invalid go {field} '{tok}'")))?;
    *idx += 2;
    Ok(val)
}

fn parse_next_u32(tokens: &[&str], idx: &mut usize, field: &str) -> Result<u32, ChessError> {
    let tok = tokens
        .get(*idx + 1)
        .ok_or_else(|| ChessError::InvalidUci(format!("go {field} missing value")))?;
    let val = tok
        .parse::<u32>()
        .map_err(|_| ChessError::InvalidUci(format!("invalid go {field} '{tok}'")))?;
    *idx += 2;
    Ok(val)
}

fn parse_next_u64(tokens: &[&str], idx: &mut usize, field: &str) -> Result<u64, ChessError> {
    let tok = tokens
        .get(*idx + 1)
        .ok_or_else(|| ChessError::InvalidUci(format!("go {field} missing value")))?;
    let val = tok
        .parse::<u64>()
        .map_err(|_| ChessError::InvalidUci(format!("invalid go {field} '{tok}'")))?;
    *idx += 2;
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_core_uci_commands() {
        assert_eq!(parse_command("").unwrap(), UciCommand::Empty);
        assert_eq!(parse_command("uci").unwrap(), UciCommand::Uci);
        assert_eq!(parse_command("isready").unwrap(), UciCommand::IsReady);
        assert_eq!(parse_command("ucinewgame").unwrap(), UciCommand::UciNewGame);
        assert_eq!(parse_command("stop").unwrap(), UciCommand::Stop);
        assert_eq!(parse_command("ponderhit").unwrap(), UciCommand::PonderHit);
        assert_eq!(parse_command("quit").unwrap(), UciCommand::Quit);
        assert_eq!(parse_command("d").unwrap(), UciCommand::Display);
        assert_eq!(parse_command("bench").unwrap(), UciCommand::Bench(None));
        assert_eq!(
            parse_command("bench 6").unwrap(),
            UciCommand::Bench(Some(6))
        );
    }

    #[test]
    fn parses_setoption_position_and_go() {
        assert_eq!(
            parse_command("setoption name Move Overhead value 25").unwrap(),
            UciCommand::SetOption {
                name: "Move Overhead".into(),
                value: Some("25".into())
            }
        );
        assert_eq!(
            parse_command("setoption name Clear Hash").unwrap(),
            UciCommand::SetOption {
                name: "Clear Hash".into(),
                value: None
            }
        );

        let pos_cmd = parse_command("position startpos moves e2e4 e7e5").unwrap();
        assert_eq!(
            pos_cmd,
            UciCommand::Position {
                position: Position::startpos(),
                moves: vec!["e2e4".into(), "e7e5".into()]
            }
        );

        let fen_cmd =
            parse_command("position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0 1 moves e2e4").unwrap();
        assert!(matches!(fen_cmd, UciCommand::Position { moves, .. } if moves == ["e2e4"]));

        let go = parse_command(
            "go depth 6 nodes 50000 movetime 1000 wtime 60000 btime 60000 winc 1000 binc 1000 movestogo 20 infinite perft 3 ponder",
        )
        .unwrap();
        assert_eq!(
            go,
            UciCommand::Go(GoParams {
                depth: Some(6),
                nodes: Some(50_000),
                movetime: Some(1000),
                wtime: Some(60_000),
                btime: Some(60_000),
                winc: Some(1000),
                binc: Some(1000),
                movestogo: Some(20),
                infinite: true,
                ponder: true,
                perft: Some(3),
            })
        );
    }

    #[test]
    fn rejects_invalid_commands() {
        assert!(parse_command("bogus").is_err());
        assert!(parse_command("bench nope").is_err());
        assert!(parse_command("setoption value 1").is_err());
        assert!(parse_command("setoption name value 1").is_err());
        assert!(parse_command("setoption name").is_err());
        assert!(parse_command("position").is_err());
        assert!(parse_command("position bad").is_err());
        assert!(parse_command("go depth").is_err());
        assert!(parse_command("go depth nope").is_err());
        assert!(parse_command("go nodes nope").is_err());
        assert!(parse_command("go perft nope").is_err());
    }
}
