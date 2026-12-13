using Xunit;

namespace Ormesh.Tests;

public class OrmeshGrammarTests
{
    [Theory]
    [InlineData("The stone falls.", "gat upejet")]
    [InlineData("The river comes.", "viri inejif")]
    [InlineData("The king loves the mother.", "akhy emedep sesenijes")]
    [InlineData("The wolf dies.", "urk khomur")]
    [InlineData("The wind sings.", "shuf lirif")]
    [InlineData("The meat falls.", "drep upejif")]
    public void HarmonyHiatusAndFinalDevoicing(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The dog sleeps.", "rekh sudur")]
    [InlineData("My name waits.", "izhin ebif")]
    [InlineData("The horses run.", "puladar gelchirer")]
    [InlineData("The two birds sleep.", "chivik suduruk")]
    [InlineData("The dog that sleeps fell.", "suchith rekh upejezhir")]
    [InlineData("The man runs.", "bargo geltes")]
    [InlineData("The nights come.", "moktar inejiver")]
    public void LenitionAndPalatalisation(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The woman sees the dog.", "selit rekhep rizeves")]
    [InlineData("The friend hears the bird.", "lin chivep rukunos")]
    [InlineData("The moon does not see the two birds.", "ajo chivigep kirizefkywur")]
    [InlineData("The two bears will eat the fishes.", "obaguk mezegerep zharumadushuruk")]
    public void PresentAndFutureAreAccusative(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The woman saw the dog.", "selidek rekh sezevezhir")]
    [InlineData("The wolf bit the hunter.", "urgok zhivan ruchagados")]
    [InlineData("The fire killed the tree.", "peshek zot vudykhadat")]
    [InlineData("The hunters followed the bear.", "zhivanarok obak zhasowargadur")]
    public void PastIsErgative(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("We (exclusive) did not see you (dual), reportedly.", "zhenezevetkyshejethik")]
    [InlineData("You (plural) will not find us (dual exclusive), apparently.", "kinewelejishkywomathar")]
    [InlineData("We (dual inclusive) will follow you (plural).", "zhathawargusholuk")]
    [InlineData("You (dual) called me.", "kithajishuwadun")]
    [InlineData("We (inclusive) fear you (singular).", "thejideler")]
    [InlineData("I love you (singular).", "thesenijin")]
    public void PronounsAreOnlyMarkers(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("I went.", "veshezhin")]
    [InlineData("I did not go.", "umatkywun")]
    [InlineData("I will not go.", "umushkywun")]
    [InlineData("The people came.", "kelf dagadosar")]
    [InlineData("The trees did not come.", "zent dagatkywadar")]
    [InlineData("The child does not know me.", "nyk nathapkywos")]
    [InlineData("The child did not know me.", "nygok sothabatkywun")]
    [InlineData("The child knew me.", "nygok sowogiladun")]
    [InlineData("The bear did not eat the fish.", "obagok mezek runoghatkywur")]
    public void IrregularVerbStems(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The bad cat carries the pot.", "vopi nup thukap tabotur")]
    [InlineData("The cats carried the pots.", "nuparok thukar zharubotadadar")]
    [InlineData("The bad cats did not carry the two pots.", "vopiwar nuparok thukuk zharubotatkywaduk")]
    public void RootsThatDoNotLenite(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The two hands fell.", "pavu upejedechik")]
    [InlineData("The two trees fell.", "zoduk upejedechik")]
    [InlineData("The two people will come.", "dhumuk inejisheshik")]
    [InlineData("The trees did not fall.", "zent upejetkywadar")]
    [InlineData("Your (dual) hands took my knife.", "pamarathugok keshin zheterebedet")]
    public void DualAndIrregularNumber(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The 13 red pots fell.", "luwulzhaghgasha keze thuk upejededer")]
    [InlineData("The 6 kings laughed.", "gashon akhy zigedeser")]
    [InlineData("The 36 fires died.", "rugokh pesh khomaduvar")]
    [InlineData("The 215 birds sing.", "dhinildhingazhdhinruchi chif lirirer")]
    [InlineData("The 108 people laugh.", "mevrugon dhum zigeser")]
    [InlineData("The 42 snakes swim.", "gashruchi sithe ghyzurar")]
    [InlineData("The 7 knives fell.", "luwulgasha kes upejededer")]
    [InlineData("The 180 nights came.", "dhinrugokh mokt dagaduvar")]
    [InlineData("The 143 stones fell.", "dhinildhingashmevruga gat upejededer")]
    [InlineData("The 11 friends laugh.", "dhinilgashon lin zigeser")]
    [InlineData("The 30 friends laugh.", "dhingashon lin zigeser")]
    [InlineData("The 28 wolves ran.", "obulobgashi urk geltezhirer")]
    [InlineData("The 12 hunters waited.", "zhaghgashon zhivan ebedeser")]
    [InlineData("The 100 small fishes swim, apparently.", "obulobgazhakruchi richi mezek ghyzomurar")]
    public void NumeralsInBaseSix(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The big man sees the big bear.", "akrawon bargo guri obagap rizeves")]
    [InlineData("The big white hunters see the two small red birds.", "akrawonar eluwonar zhivanar richijik kezhijik chivigep kirizeveser")]
    [InlineData("The fast wise woman hears the wet strong wind.", "ilejen jithen selit zhubokh takhokh shufap vukunos")]
    [InlineData("The hungry wolves follow the two young horses.", "mechijer urgar deshijik puladugap kiruwargurar")]
    [InlineData("The two red suns will die.", "kezenik irejik khomushosuk")]
    [InlineData("The young good children love the white moon.", "deshener sibener nygar eluji ajowap risenijeser")]
    public void AdjectiveAgreement(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("Our (exclusive) father loves my two horses.", "torugunar puladugunap kirisenijes")]
    [InlineData("Your (singular) dreams will not die.", "nevejereth khomushkywuvar")]
    [InlineData("Your (plural) king killed our (inclusive) friends.", "akhywatharok linereler sodykhadosar")]
    [InlineData("The 19 wise mothers will hear our (dual exclusive) two songs.", "luwulmevgashon jithen emet lejowugunugap kivukunushosar")]
    public void PronounPossessors(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The hunter's hands broke the 13 red pots.", "zhivanosh pamarosok luwulzhaghgasha keze thuk zhetetezhededer")]
    [InlineData("My mother's friend's dog sleeps.", "emezhinesh linesesh rekhes sudur")]
    [InlineData("The 3 wolves' meat fell.", "mevi urgosh drebirer upejezhif")]
    [InlineData("The river's song called the people's children.", "virijesh lejowuvok kelvesh nygarosar vujishuwadosar")]
    [InlineData("The two kings' enemies will come.", "akhywugosh gozharosuk inejisheser")]
    [InlineData("The old tree's name died.", "mora zodosh izet khomaduf")]
    public void NounPossessors(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("Did you (singular) sleep?", "sudadathmu")]
    [InlineData("Does the hunter wait?", "zhivamu ebes")]
    [InlineData("Did the hunter see the wolf?", "zhivanokmu urk sezevezhir")]
    [InlineData("Do the 5 friends laugh?", "dhinemi lin zigeser")]
    [InlineData("Will the white bird not sing, reportedly?", "elujimu chif lirishkyshejir")]
    [InlineData("Did my friend come?", "linimi dagados")]
    [InlineData("Will we (inclusive) not eat the meat?", "drebebmi vumadushkywolar")]
    [InlineData("Did we (inclusive) not wait?", "ebetkywolarmu")]
    [InlineData("Does the night come?", "moktmu inejif")]
    public void QuestionClitic(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The stones will not fall, apparently.", "gadar upejishkywomadar")]
    [InlineData("The stones did not fall, reportedly.", "gadar upejetkyshejeder")]
    [InlineData("Our (dual inclusive) boat fell, reportedly.", "ludholuk upejetshejet")]
    [InlineData("The two bears will eat the fishes, reportedly.", "obaguk mezegerep zharumadushejirik")]
    [InlineData("I heard you (plural), reportedly.", "nakunatshejether")]
    [InlineData("You (plural) will break the two doors, apparently.", "evichigep kitetezhishemether")]
    public void EvidentialsAndNegation(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The woman that saw the dog slept.", "rekh rizevezhith selit sudados")]
    [InlineData("The woman that sees the dog sleeps.", "rekhep rizevith selit sudos")]
    [InlineData("The dog that sleeps does not bite me.", "suchith rekh nachakhkywur")]
    [InlineData("The king heard the bird that sang.", "akhywok lirezhith chif sokunadur")]
    [InlineData("My mother's dog that bit the king's child ran.", "akhywosh nygos sochagazhith emezhinesh rekhes geltezhir")]
    public void SubjectRelativeClauses(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The dog that the woman saw slept.", "selidek sezevedekh rekh sudadur")]
    [InlineData("The dog that I will not follow runs.", "nawargushkywakh rekh gelchir")]
    [InlineData("The fish that we (exclusive) ate swam.", "zhananoghadakh mezek ghyzadur")]
    [InlineData("The woman sees the dog that the woman sees.", "selit selit sezevekh rekhep rizeves")]
    public void ObjectRelativeClauses(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The woman that the 3 dogs bit killed the wolf.", "mevi rekhek zharuchagadakh selidek urk sodykhadur")]
    [InlineData("The two hunters that did not find the wet road followed the river that the old king feared.", "zhuba aro tewelejetkyjith zhivanugok moron akhywok sejidedekh viri kisowargaduf")]
    [InlineData("The cat that the two big men did not see took our (inclusive) meat.", "akrawonuk bargowugok kisezevetkywakh nupok drebeler rirebezhif")]
    public void RelativeClauseInsideErgativeArgument(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("Did the wolf that bit me die?", "nachagazhithmu urk khomadur")]
    [InlineData("Will the child that your (dual) dogs follow find the road?", "rekherethikmi zharuwargakh nyk arowap tewelejishes")]
    [InlineData("Did the hunter's 23 strong friends that came not break the door that you (plural) made, reportedly?", "dagazhithmu zhivanosh dhinilmevgashon takhon linesek zhathapurywadakh evik zhesetezhetkyshejet")]
    public void QuestionsWithRelativeClauses(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));

    [Theory]
    [InlineData("The 35 hungry wolves that our (dual exclusive) enemy's two black dogs did not follow will not eat my father's 71 small fishes, apparently.", "gozhunugosh nythiwuk rekhigesek kiruwargatkywakh dhinildhingashi mechi urk torugunosh dhinildhingashruchi richi mezegesep zharumadushkywomurar")]
    [InlineData("The 3 kings' mothers did not know the two wise children's names, apparently.", "meven akhywosh emedereserek jithenik nygugosh izereshik zhasothabatkywomuvar")]
    [InlineData("Did the 35 old women see the 71 black dogs?", "dhinildhingashomu moron selidek dhinildhingashruchi nythi rekh zhesezevezhirer")]
    public void EverythingAtOnce(string english, string ormesh) => Assert.Equal(ormesh, Translator.ToOrmesh(english));
}
