import axios from 'axios';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const ADMIN_USERNAME = 'bishaladmin';
const ADMIN_PASSWORD = 'plbishal3268';

// Helper to get headers with Basic Auth
const getApiHeaders = () => ({
  'Content-Type': 'application/json',
  'Authorization': 'Basic ' + btoa(`${ADMIN_USERNAME}:${ADMIN_PASSWORD}`)
});

export const predictMatch = async (homeTeam, awayTeam, homeFormation = null, awayFormation = null) => {
  try {
    const response = await axios.post(`${API_BASE_URL}/api/predict`, {
      home_team: homeTeam,
      away_team: awayTeam,
      home_formation: homeFormation || 'Auto-Predict',
      away_formation: awayFormation || 'Auto-Predict'
    }, {
      headers: getApiHeaders()
    });
    return response.data;
  } catch (error) {
    console.error('Prediction API error:', error);
    throw error;
  }
};

export const getTeams = async () => {
  try {
    const response = await axios.get(`${API_BASE_URL}/api/teams`, {
      headers: getApiHeaders()
    });
    return response.data.teams;
  } catch (error) {
    console.error('Teams API error:', error);
    return [
      'AFC Bournemouth',
      'Arsenal FC',
      'Aston Villa FC',
      'Brentford FC',
      'Brighton & Hove Albion FC',
      'Chelsea FC',
      'Coventry City FC',
      'Crystal Palace FC',
      'Everton FC',
      'Fulham FC',
      'Hull City AFC',
      'Ipswich Town FC',
      'Leeds United FC',
      'Liverpool FC',
      'Manchester City FC',
      'Manchester United FC',
      'Newcastle United FC',
      'Nottingham Forest FC',
      'Sunderland AFC',
      'Tottenham Hotspur FC',
    ];
  }
};

export const getTeamStats = async (teamName) => {
  try {
    const response = await axios.get(`${API_BASE_URL}/api/team-stats/${encodeURIComponent(teamName)}`, {
      headers: getApiHeaders()
    });
    return response.data;
  } catch (error) {
    console.error('Team stats API error:', error);
    return null;
  }
};

export const getModelInfo = async () => {
  try {
    const response = await axios.get(`${API_BASE_URL}/api/model-info`, {
      headers: getApiHeaders()
    });
    return response.data;
  } catch (error) {
    console.error('Model info API error:', error);
    return {
      base_model: { accuracy: '47.5%', features: 86 },
      lineup_model: { accuracy: '47.5%', features: 97 }
    };
  }
};

/**
 * Fetch the list of historical seasons available in the database.
 * Returns: { seasons: [{ season: "2020-21", season_year: 2020, team_count: 20 }, ...] }
 */
export const getAvailableSeasons = async () => {
  try {
    const response = await axios.get(`${API_BASE_URL}/standings/seasons`, {
      headers: getApiHeaders()
    });
    return response.data;
  } catch (error) {
    console.error('Available seasons API error:', error);
    return { seasons: [] };
  }
};

/**
 * Fetch final standings for a specific historical PL season.
 * @param {string} season  e.g. "2020-21"
 * Returns: { season, standings: [...], last_updated }
 */
export const getHistoricalStandings = async (season) => {
  try {
    const response = await axios.get(
      `${API_BASE_URL}/standings/history`,
      {
        params: { season },
        headers: getApiHeaders()
      }
    );
    return response.data;
  } catch (error) {
    console.error(`Historical standings API error (${season}):`, error);
    return null;
  }
};
