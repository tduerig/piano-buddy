const { withAppBuildGradle } = require('expo/config-plugins');

/**
 * Wires Android release signing from a local signing.properties file
 * (never committed to git) when present at build time.
 * Looks for PIANO_BUDDY_SIGNING_PROPERTIES env var or ~/.keystores/piano-buddy-signing.properties.
 */
module.exports = function withReleaseSigning(config) {
  return withAppBuildGradle(config, (cfg) => {
    let contents = cfg.modResults.contents;
    if (contents.includes('pianoBuddySigningProps')) {
      return cfg;
    }

    const releaseSigningBlock = `    signingConfigs {
        debug {
            storeFile file('debug.keystore')
            storePassword 'android'
            keyAlias 'androiddebugkey'
            keyPassword 'android'
        }
        release {
            def signingPath = System.getenv("PIANO_BUDDY_SIGNING_PROPERTIES") ?: (System.getProperty("user.home") + "/.keystores/piano-buddy-signing.properties")
            def signingFile = file(signingPath)
            if (signingFile.exists()) {
                def pianoBuddySigningProps = new Properties()
                pianoBuddySigningProps.load(new FileInputStream(signingFile))
                storeFile file(pianoBuddySigningProps['storeFile'])
                storePassword pianoBuddySigningProps['storePassword']
                keyAlias pianoBuddySigningProps['keyAlias']
                keyPassword pianoBuddySigningProps['keyPassword']
            }
        }
    }`;

    contents = contents.replace(
      /    signingConfigs \{\s*debug \{[\s\S]*?\}\s*\}/,
      releaseSigningBlock,
    );

    contents = contents.replace(
      /(buildTypes \{[\s\S]*?release \{[\s\S]*?)signingConfig signingConfigs\.debug/,
      `$1def hasReleaseKey = signingConfigs.release.storeFile != null && signingConfigs.release.storeFile.exists()
            signingConfig hasReleaseKey ? signingConfigs.release : signingConfigs.debug`,
    );

    cfg.modResults.contents = contents;
    return cfg;
  });
};
