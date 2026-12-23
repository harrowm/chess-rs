//! Forsyth-Edwards Notation (FEN) parsing and formatting for `Position`.

use crate::ChessError;
use crate::board::Position;
use crate::board::types::{CastlingRights, Color, Piece, Square};

/// Standard starting position FEN.
pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    /// Parses a standard 6-field (or 4-field clockless) FEN string into a validated `Position`.
    pub fn from_fen(fen: &str) -> Result<Self, ChessError> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() != 4 && parts.len() != 6 {
            return Err(ChessError::InvalidFen(format!(
                "expected 4 or 6 FEN fields, got {}",
                parts.len()
            )));
        }

        let mut pos = Self::empty();
        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(ChessError::InvalidFen(format!(
                "expected 8 ranks, got {}",
                ranks.len()
            )));
        }

        for (r_idx, rank_str) in ranks.iter().enumerate() {
            let rank = (7 - r_idx) as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    if !(1..=8).contains(&digit) {
                        return Err(ChessError::InvalidFen(format!(
                            "invalid empty count '{ch}'"
                        )));
                    }
                    file += digit as u8;
                } else if let Some((color, piece)) = Piece::from_fen_char(ch) {
                    if file >= 8 {
                        return Err(ChessError::InvalidFen("rank overflow".into()));
                    }
                    let sq = Square::from_file_rank(file, rank);
                    pos.put_piece(color, piece, sq);
                    file += 1;
                } else {
                    return Err(ChessError::InvalidFen(format!(
                        "unexpected piece char '{ch}'"
                    )));
                }
            }
            if file != 8 {
                return Err(ChessError::InvalidFen(format!(
                    "rank {} has {file} files instead of 8",
                    rank + 1
                )));
            }
        }

        if pos.piece_bb(Color::White, Piece::King).count() != 1
            || pos.piece_bb(Color::Black, Piece::King).count() != 1
        {
            return Err(ChessError::InvalidFen(
                "position must contain exactly one White king and one Black king".into(),
            ));
        }

        pos.side = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => {
                return Err(ChessError::InvalidFen(format!(
                    "invalid side to move '{other}'"
                )));
            }
        };

        let mut castling = 0u8;
        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => castling |= CastlingRights::WK,
                    'Q' => castling |= CastlingRights::WQ,
                    'k' => castling |= CastlingRights::BK,
                    'q' => castling |= CastlingRights::BQ,
                    _ => {
                        return Err(ChessError::InvalidFen(format!(
                            "invalid castling char '{ch}'"
                        )));
                    }
                }
            }
        }
        pos.castling = CastlingRights::from_bits(castling);

        pos.ep_square = if parts[3] == "-" {
            None
        } else {
            let sq = Square::from_algebraic(parts[3])?;
            if sq.rank() != 2 && sq.rank() != 5 {
                return Err(ChessError::InvalidFen(format!(
                    "en passant square '{sq}' must be on rank 3 or 6"
                )));
            }
            Some(sq)
        };

        if parts.len() == 6 {
            pos.halfmove_clock = parts[4].parse::<u16>().map_err(|_| {
                ChessError::InvalidFen(format!("invalid halfmove clock '{}'", parts[4]))
            })?;
            pos.fullmove_number = parts[5].parse::<u16>().map_err(|_| {
                ChessError::InvalidFen(format!("invalid fullmove number '{}'", parts[5]))
            })?;
            if pos.fullmove_number == 0 {
                return Err(ChessError::InvalidFen(
                    "fullmove number must be at least 1".into(),
                ));
            }
        } else {
            pos.halfmove_clock = 0;
            pos.fullmove_number = 1;
        }

        pos.recompute_derived();
        let opp_king = pos.king_square(pos.side.flip());
        if pos.is_attacked(opp_king, pos.side) {
            return Err(ChessError::InvalidFen(
                "opponent king cannot already be in check".into(),
            ));
        }
        Ok(pos)
    }

    /// Formats the position as a standard 6-field FEN string.
    #[must_use]
    pub fn to_fen(&self) -> String {
        let mut out = String::with_capacity(80);
        for rank in (0..8u8).rev() {
            let mut empty = 0u8;
            for file in 0..8u8 {
                let sq = Square::from_file_rank(file, rank);
                if let Some((color, piece)) = self.piece_on(sq) {
                    if empty > 0 {
                        out.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    out.push(piece.to_fen_char(color));
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                out.push((b'0' + empty) as char);
            }
            if rank > 0 {
                out.push('/');
            }
        }

        out.push(' ');
        out.push(match self.side {
            Color::White => 'w',
            Color::Black => 'b',
        });
        out.push(' ');
        out.push_str(&self.castling.to_string());
        out.push(' ');
        match self.ep_square {
            Some(sq) => out.push_str(&sq.to_string()),
            None => out.push('-'),
        }
        out.push_str(&format!(
            " {} {}",
            self.halfmove_clock, self.fullmove_number
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fen_round_trips_standard_positions() {
        let fens = [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen).expect("valid FEN");
            assert_eq!(pos.to_fen(), fen);
        }
    }

    #[test]
    fn accepts_four_field_epd_style_fen() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - -").expect("4-field FEN");
        assert_eq!(pos.to_fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    }

    #[test]
    fn rejects_malformed_fens() {
        let bad = [
            "too few fields",
            "8/8/8/8/8/8/8 w - - 0 1",
            "9/8/8/8/8/8/4K3/4k3 w - - 0 1",
            "8/8/8/8/8/8/4K3/4k3X w - - 0 1",
            "8/8/8/8/8/8/4K3/4k2 w - - 0 1",
            "8/8/8/8/8/8/4K3/8 w - - 0 1",
            "8/8/8/8/8/8/4K3/4k3 x - - 0 1",
            "8/8/8/8/8/8/4K3/4k3 w X - 0 1",
            "8/8/8/8/8/8/4K3/4k3 w - e4 0 1",
            "8/8/8/8/8/8/4K3/4k3 w - - -1 1",
            "8/8/8/8/8/8/4K3/4k3 w - - 0 0",
            "8/8/8/8/8/8/4K3/4k3 w - - 0 abc",
            "8/8/8/8/8/8/4K3/4k2? w - - 0 1",
            "8/8/8/8/8/8/5k2/4K3 w - - 0 1",
        ];
        for fen in bad {
            assert!(Position::from_fen(fen).is_err(), "should reject: {fen}");
        }
    }
}
